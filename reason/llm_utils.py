import os
import time
import openai
from vllm import LLM, SamplingParams
from openai import OpenAI
from functools import partial
from prompts import icl_user_prompt, icl_ass_prompt


def llm_init(model_name, tensor_parallel_size=1, max_seq_len_to_capture=8192, max_tokens=4000, seed=0, temperature=0, frequency_penalty=0):
    if "gpt" not in model_name:
        client = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            max_seq_len_to_capture=max_seq_len_to_capture,
            # Keep vLLM's effective max model length aligned with the capture
            # length; otherwise Llama 3.1 defaults to 128K and can exhaust KV
            # cache on 24GB GPUs before inference even starts.
            max_model_len=max_seq_len_to_capture,
            gpu_memory_utilization=0.95,
        )
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty,
            seed=seed,
        )
        llm = partial(client.chat, sampling_params=sampling_params, use_tqdm=False)
        llm._vllm_client = client
        llm._sampling_params = sampling_params
        llm._tokenizer = client.get_tokenizer()
    else:
        # api_key = input("Enter OpenAI API key: ")
        # os.environ["OPENAI_API_KEY"] = api_key
        client = OpenAI()
        llm = partial(client.chat.completions.create, model=model_name, seed=seed, temperature=temperature, max_tokens=max_tokens)
    return llm


def get_outputs(outputs, model_name):
    if "gpt" not in model_name:
        return outputs[0].outputs[0].text
    else:
        return outputs.choices[0].message.content


def get_batch_outputs(outputs, model_name):
    if "gpt" in model_name:
        return [get_outputs(output, model_name) for output in outputs]
    return [output.outputs[0].text for output in outputs]


def build_conversation(prompts, mode):
    conversation = []
    if 'sys' in mode:
        conversation.append({"role": "system", "content": prompts['sys_query']})

    if 'icl' in mode:
        conversation.append({"role": "user", "content": icl_user_prompt})
        conversation.append({"role": "assistant", "content": icl_ass_prompt})

    if 'sys' in mode:
        conversation.append({"role": "user", "content": prompts['user_query']})
    return conversation


def should_double_check(output):
    text = str(output or "").lower()
    return (
        'ans:' not in text
        or "ans: not available" in text
        or "ans: no information available" in text
    )


def run_chat_batch(llm, conversations, model_name):
    if not conversations:
        return []
    if "gpt" in model_name:
        # The OpenAI client path is kept sequential to avoid changing API rate
        # and retry semantics. vLLM uses real batching below.
        return [
            get_outputs(llm(messages=conversation), model_name)
            for conversation in conversations
        ]

    client = getattr(llm, "_vllm_client", None)
    sampling_params = getattr(llm, "_sampling_params", None)
    tokenizer = getattr(llm, "_tokenizer", None)
    if client is None or sampling_params is None or tokenizer is None:
        return [
            get_outputs(llm(messages=conversation), model_name)
            for conversation in conversations
        ]

    prompts = [
        tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        for conversation in conversations
    ]
    return get_batch_outputs(
        client.generate(prompts, sampling_params=sampling_params, use_tqdm=False),
        model_name,
    )


def llm_inf(llm, prompts, mode, model_name):
    res = []
    if 'sys' in mode:
        conversation = build_conversation(prompts, mode)
        outputs = get_outputs(llm(messages=conversation), model_name)
        res.append(outputs)

    if 'sys_cot' in mode:
        if 'clear' in mode:
            conversation = []
        conversation.append({"role": "assistant", "content": outputs})
        conversation.append({"role": "user", "content": prompts['cot_query']})
        outputs = get_outputs(llm(messages=conversation), model_name)
        res.append(outputs)
    elif "dc" in mode:
        if should_double_check(res[0]):
            conversation.append({"role": "user", "content": prompts['cot_query']})
            outputs = get_outputs(llm(messages=conversation), model_name)
            res[0] = outputs
        res.append("")
    else:
        res.append("")

    return res


def llm_inf_with_retry(llm, each_qa, llm_mode, model_name, max_retries):
    retries = 0
    while retries < max_retries:
        try:
            return llm_inf(llm, each_qa, llm_mode, model_name)
        except openai.RateLimitError as e:
            wait_time = (2 ** retries) * 5  # Exponential backoff
            print(f"Rate limit error encountered. Retrying in {wait_time} seconds...")
            time.sleep(wait_time)
            retries += 1
    raise Exception("Max retries exceeded. Please check your rate limits or try again later.")


def llm_inf_all(llm, each_qa, llm_mode, model_name, max_retries=5):
    if 'gpt' in model_name:
        return llm_inf_with_retry(llm, each_qa, llm_mode, model_name, max_retries)
    else:
        return llm_inf(llm, each_qa, llm_mode, model_name)


def llm_inf_all_batch(llm, records, llm_mode, model_name):
    """Batch Reader inference for vLLM-backed local models.

    Returns the same shape as repeated llm_inf_all: a list of [answer, cot].
    """
    if not records:
        return []
    if "gpt" in model_name:
        return [llm_inf_all(llm, record, llm_mode, model_name) for record in records]

    conversations = [build_conversation(record, llm_mode) for record in records]
    first_outputs = run_chat_batch(llm, conversations, model_name)
    results = [[output, ""] for output in first_outputs]

    if 'sys_cot' in llm_mode:
        cot_conversations = []
        for record, conversation, output in zip(records, conversations, first_outputs):
            cot_conversation = [] if 'clear' in llm_mode else list(conversation)
            cot_conversation.append({"role": "assistant", "content": output})
            cot_conversation.append({"role": "user", "content": record["cot_query"]})
            cot_conversations.append(cot_conversation)
        cot_outputs = run_chat_batch(llm, cot_conversations, model_name)
        for result, cot_output in zip(results, cot_outputs):
            result[1] = cot_output
    elif "dc" in llm_mode:
        retry_items = [
            (idx, record, conversation)
            for idx, (record, conversation, output) in enumerate(zip(records, conversations, first_outputs))
            if should_double_check(output)
        ]
        retry_conversations = [
            list(conversation) + [{"role": "user", "content": record["cot_query"]}]
            for _, record, conversation in retry_items
        ]
        retry_outputs = run_chat_batch(llm, retry_conversations, model_name)
        for (idx, _, _), retry_output in zip(retry_items, retry_outputs):
            results[idx][0] = retry_output

    return results
