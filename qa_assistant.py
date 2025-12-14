import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

# Load pre-trained model & tokenizer (PyTorch-compatible)
model_name = "distilbert-base-cased-distilled-squad"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

# Ensure model is in eval mode (no gradients)
model.eval()

# Read policy document
with open("policy.txt", "r") as f:
    context = f.read()

print("🧠 Policy Q&A Assistant (PyTorch + Transformers)")
print("Type 'quit' to exit.\n")

while True:
    question = input("❓ Your question: ").strip()
    if question.lower() == "quit":
        break
    if not question:
        continue

    # Tokenize input (question + context)
    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",       # PyTorch tensors
        truncation=True,
        max_length=512,
        padding=True
    )

    # Forward pass (no gradient)
    with torch.no_grad():
        outputs = model(**inputs)

    # Get start and end logits
    start_logits = outputs.start_logits
    end_logits = outputs.end_logits

    # Find best start and end positions
    start_idx = torch.argmax(start_logits)
    end_idx = torch.argmax(end_logits)

    # Convert token indices back to text
    input_ids = inputs["input_ids"][0]
    answer_ids = input_ids[start_idx : end_idx + 1]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)

    # Simple confidence (max softmax score)
    start_probs = torch.softmax(start_logits, dim=1)
    end_probs = torch.softmax(end_logits, dim=1)
    confidence = (start_probs[0, start_idx] + end_probs[0, end_idx]).item() / 2

    print(f"💡 Answer: {answer}")
    print(f"   Confidence: {confidence:.2f}\n")