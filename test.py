import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import re
import json
from datetime import datetime

import torch
import torch.nn.functional as F

from transformers import Qwen3ForCausalLM, AutoTokenizer, AutoModel, AutoModelForCausalLM

def parse_tool_calls(text):
    pattern = r"<tool_call>\s*(\{.*?\})\s*</tool_call>"
    matches = re.findall(pattern, text, re.DOTALL)

    tool_calls = []
    for match in matches:
        try:
            data = json.loads(match)
            tool_calls.append({"name": data["name"], "arguments": data["arguments"]})
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
    return tool_calls


def test_qwen3_tool_use():
    # model_id = "Qwen/Qwen3-4B-Instruct-2507"
    # model_id = "Qwen/Qwen3-1.7B"
    model_id = "Qwen/Qwen3-8B"
    
    model = Qwen3ForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_id,
        cache_dir="../model",
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    print(model)

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_id,
        cache_dir="../model",
        trust_remote_code=True,
    )
    print(tokenizer)
    print("Chat Template:", tokenizer.chat_template)

    def get_current_date():
        return datetime.now().strftime("%Y-%m-%d")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_date",
                "description": "Get current date in YYYY-MM-DD format.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    ]

    tool_handlers = {"get_current_date": lambda **kw: get_current_date()}

    prompt = "今天的日期是什么?"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print("text:", text)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # conduct text completion
    generated_ids = model.generate(**model_inputs, max_new_tokens=16384)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :].tolist()

    content = tokenizer.decode(output_ids, skip_special_tokens=True)

    print("content:", content)

    if "<tool_call>" in content:
        tools_response = parse_tool_calls(content)
        print("tool use command: ", tools_response)

        for tool in tools_response:
            handler = tool_handlers.get(tool["name"])
            output = handler(**tool["arguments"])
            print("tool use result: ", output[:200])


def test_qwen3_embedding():
    def last_token_pool(
        last_hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths,
            ]

    def get_detailed_instruct(task_description: str, query: str) -> str:
        return f"Instruct: {task_description}\nQuery:{query}"

    # Each query must come with a one-sentence instruction that describes the task
    task = "Given a web search query, retrieve relevant passages that answer the query"

    queries = [
        get_detailed_instruct(task, "What is the capital of China?"),
        get_detailed_instruct(task, "Explain gravity"),
    ]
    # No need to add instruction for retrieval documents
    documents = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
    ]
    input_texts = queries + documents

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-Embedding-0.6B", padding_side="left", 
        cache_dir="../model"
    )
    model = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", cache_dir="../model", device_map="cuda:0", dtype=torch.float16)

    # We recommend enabling flash_attention_2 for better acceleration and memory saving.
    # model = AutoModel.from_pretrained('Qwen/Qwen3-Embedding-0.6B', attn_implementation="flash_attention_2", torch_dtype=torch.float16).cuda()

    max_length = 8192

    # Tokenize the input texts
    batch_dict = tokenizer(
        input_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch_dict.to(model.device)
    with torch.inference_mode():
        outputs = model(**batch_dict)
    
    embeddings = last_token_pool(
        outputs.last_hidden_state, batch_dict["attention_mask"]
    )  # get embedding
    print(embeddings)

    # normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=1)
    scores = embeddings[:2] @ embeddings[2:].T
    print(
        scores.tolist()
    )  # [[0.7645568251609802, 0.14142508804798126], [0.13549736142158508, 0.5999549627304077]]


def test_qwen3_rerank():

    def format_instruction(instruction, query, doc):
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction,query=query, doc=doc)
        return output

    def process_inputs(pairs):
        inputs = tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False, max_length=max_length - len(prefix_tokens) - len(suffix_tokens)
        )
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = prefix_tokens + ele + suffix_tokens
        inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=max_length)
        for key in inputs:
            inputs[key] = inputs[key].to(model.device)
        return inputs

    @torch.no_grad()
    def compute_logits(inputs, **kwargs):
        batch_scores = model(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, token_true_id]
        false_vector = batch_scores[:, token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    # model_id = "Qwen/Qwen3-Reranker-0.6B"
    model_id = "Qwen/Qwen3-Reranker-4B"

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side='left', cache_dir="../model")
    model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir="../model", dtype=torch.float16, device_map="auto").eval()
    # We recommend enabling flash_attention_2 for better acceleration and memory saving.
    # model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B", torch_dtype=torch.float16, attn_implementation="flash_attention_2").cuda().eval()
    token_false_id = tokenizer.convert_tokens_to_ids("no")
    token_true_id = tokenizer.convert_tokens_to_ids("yes")
    max_length = 8192

    prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
            
    task = 'Given a web search query, retrieve relevant passages that answer the query'

    queries = ["What is the capital of China?",
        "Explain gravity",
    ]

    documents = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
    ]

    pairs = [format_instruction(task, query, doc) for query, doc in zip(queries, documents)]

    # Tokenize the input texts
    inputs = process_inputs(pairs)
    scores = compute_logits(inputs)

    print("scores: ", scores)


if __name__ == "__main__":
    # test_qwen3_tool_use()

    # test_qwen3_embedding()

    test_qwen3_rerank()
