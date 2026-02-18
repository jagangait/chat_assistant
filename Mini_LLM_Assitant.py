import torch
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# ---------------- CONFIG ----------------
MODEL_NAME = "gpt2"  # gpt2 is fast for local testing
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD MODEL ----------------
print(f"Loading model {MODEL_NAME} on {DEVICE}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
    
    # Use text-generation pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        device=0 if DEVICE=="cuda" else -1,
        pad_token_id=tokenizer.eos_token_id
    )

    # Wrap pipeline for LangChain
    llm = HuggingFacePipeline(pipeline=pipe)
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

# ---------------- LANGCHAIN SETUP ----------------
# Custom prompt to guide GPT-2 a bit better
template = """The following is a friendly conversation between a human and an AI. The AI is talkative and provides lots of specific details from its context. If the AI does not know the answer to a question, it truthfully says it does not know.

Current conversation:
{history}
Human: {input}
AI:"""

prompt = PromptTemplate(input_variables=["history", "input"], template=template)

# Memory to keep track of the conversation
memory = ConversationBufferMemory()

# Conversation Chain
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    prompt=prompt,
    verbose=False
)

# ---------------- CHAT LOOP ----------------
print("\n" + "="*50)
print("Local LLM Chatbot Ready! Type 'exit' to quit.")
print("="*50 + "\n")

while True:
    try:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        
        if not user_input.strip():
            continue

        # Invoke the chain
        response = conversation.predict(input=user_input)

        # Clean up response (GPT-2 can be verbose with repeating prompts)
        # We only want the AI's part after the "AI:" tag
        if "AI:" in response:
            response = response.split("AI:")[-1].strip()

        print(f"\nAssistant: {response}\n")
        
    except KeyboardInterrupt:
        print("\nGoodbye!")
        break
    except Exception as e:
        print(f"\nError: {e}\n")
