
from tokenizers import Tokenizer, Padding, Truncation

# Load tokenizer
tokenizer = Tokenizer.from_file("models/minilm/tokenizer.json")

# Configure truncation to 256 tokens
tokenizer.truncation = Truncation(max_length=256)

# Configure padding to 256 tokens
tokenizer.padding = Padding(
    direction="right",
    pad_id=0,
    pad_type_id=0,
    pad_token="[PAD]",
    length=256
)

# Compile tokenizer
compiled_tokenizer = tokenizer.compile()

# Test with longer text
text = "Machine learning is a field of artificial intelligence. " * 40

encoded = compiled_tokenizer.encode(text)

print("Tokenizer configured successfully!")
print("Total token positions:", len(encoded.ids))
print("Actual tokens:", sum(encoded.attention_mask))
print("Maximum allowed tokens: 256")
