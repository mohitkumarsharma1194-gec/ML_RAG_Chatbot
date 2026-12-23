
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer, Padding, Truncation


class MiniLMONNXEmbeddings:

    def __init__(self):

        # Step 1: Load tokenizer
        self.tokenizer = Tokenizer.from_file(
            "models/minilm/tokenizer.json"
        )

        # Step 2: Configure tokenizer
        self.tokenizer.truncation = Truncation(
            max_length=256
        )

        self.tokenizer.padding = Padding(
            direction="right",
            pad_id=0,
            pad_type_id=0,
            pad_token="[PAD]",
            length=256
        )

        self.compiled_tokenizer = self.tokenizer.compile()

        # Step 3: Load ONNX model
        self.session = ort.InferenceSession(
            "models/minilm/model.onnx",
            providers=["CPUExecutionProvider"]
        )

        print("MiniLM ONNX Embedding Model Loaded!")

    # Generate embeddings for multiple documents
    def embed_documents(self, texts):

        embeddings = []

        for text in texts:

            # Convert text into tokens
            encoded = self.compiled_tokenizer.encode(text)

            # Convert tokens into NumPy arrays
            inputs = {
                "input_ids": np.array(
                    [encoded.ids], dtype=np.int64
                ),
                "attention_mask": np.array(
                    [encoded.attention_mask], dtype=np.int64
                ),
                "token_type_ids": np.array(
                    [encoded.type_ids], dtype=np.int64
                )
            }

            # Generate embedding
            output = self.session.run(
                ["sentence_embedding"],
                inputs
            )[0][0]

            embeddings.append(output.astype(float).tolist())

        return embeddings

    # Generate embedding for a user query
    def embed_query(self, text):

        return self.embed_documents([text])[0]


# Test the embedding module
if __name__ == "__main__":

    embedding_model = MiniLMONNXEmbeddings()

    sample_texts = [
        "Machine learning is a branch of artificial intelligence.",
        "Python is a popular programming language."
    ]

    vectors = embedding_model.embed_documents(sample_texts)

    print("\nTotal embeddings generated:", len(vectors))
    print("First embedding dimensions:", len(vectors[0]))
    print("Second embedding dimensions:", len(vectors[1]))

    query_vector = embedding_model.embed_query(
        "What is machine learning?"
    )

    print("Query embedding dimensions:", len(query_vector))

