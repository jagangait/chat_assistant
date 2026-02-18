# Code Explanation: Mini_LLM_Assitant.py

This document provides a line-by-line breakdown of the local LLM chat assistant script.

## 1. Imports
```python
import torch
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
```
- `torch`: The core deep learning library used to run the model.
- `sys`: Used for system-level operations, like exiting the script if an error occurs.
- `transformers`: Provides the `AutoTokenizer` and `AutoModelForCausalLM` to load pretrained models from Hugging Face.
- `pipeline`: A high-level helper from Transformers to perform tasks like text generation.
- `HuggingFacePipeline`: A LangChain wrapper that allows us to use Hugging Face models within the LangChain ecosystem.
- `ConversationChain`: A LangChain component that manages the "chat" logic (prompt -> model -> response).
- `ConversationBufferMemory`: Keeps track of the history of the conversation so the AI "remembers" what was said.
- `PromptTemplate`: Allows us to define a structured prompt for the AI.

## 2. Configuration
```python
MODEL_NAME = "gpt2"  # gpt2 is fast for local testing
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```
- `MODEL_NAME`: The name of the model to download/load. "gpt2" is very small and fast.
- `MAX_NEW_TOKENS`: Limits how many words the AI can generate in one go.
- `TEMPERATURE`: Controls randomness. 0.7 is a good balance between creative and logical.
- `DEVICE`: Automatically detects if you have an NVIDIA GPU (`cuda`) or if it should use the `cpu`.

## 3. Loading the Model
```python
print(f"Loading model {MODEL_NAME} on {DEVICE}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        device=0 if DEVICE=="cuda" else -1,
        pad_token_id=tokenizer.eos_token_id
    )

    llm = HuggingFacePipeline(pipeline=pipe)
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)
```
- We load the **tokenizer** (converts text to numbers) and the **model** (the brain).
- `.to(DEVICE)` moves the model to your GPU or CPU.
- `pipeline("text-generation", ...)` creates a standard interface for generating text.
- `HuggingFacePipeline(pipeline=pipe)` turns that pipeline into a LangChain "LLM" object.

## 4. LangChain Setup
```python
template = """The following is a friendly conversation between a human and an AI...
Current conversation:
{history}
Human: {input}
AI:"""

prompt = PromptTemplate(input_variables=["history", "input"], template=template)
memory = ConversationBufferMemory()
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    prompt=prompt,
    verbose=False
)
```
- `template`: A set of instructions for the AI. We include `{history}` and `{input}` placeholders which LangChain fills in automatically.
- `memory`: Initializes a "buffer" that stores previous messages.
- `conversation`: Combines the Model (LLM), Memory, and Prompt into one easy-to-use "chain".

## 5. The Chat Loop
```python
while True:
    try:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        
        response = conversation.predict(input=user_input)

        if "AI:" in response:
            response = response.split("AI:")[-1].strip()

        print(f"\nAssistant: {response}\n")
```
- `while True`: Runs the chat until you stop it.
- `input("You: ")`: Waits for you to type something.
- `conversation.predict(...)`: This is where the magic happens. LangChain gets the history, combines it with your input, sends it to the model, and gets a response.
- `response.split("AI:")[-1].strip()`: GPT-2 sometimes repeats the entire prompt. This line cuts out the extra text so you only see the AI's actual answer.
