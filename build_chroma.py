import pandas as pd
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
data = pd.read_csv("laws_with_QA_langchain_combined.csv") 



metadata = data[["part", "article_id","chapter","title"]].to_dict("records")


# Load model directly

embeddings = HuggingFaceEmbeddings(
    model_name="jinaai/jina-embeddings-v3",
    model_kwargs={  
        "trust_remote_code": True}
    )


# One fixed id per CSV row, so a rerun updates the stored rows instead of adding copies.
ids = [f"row-{i}" for i in range(len(data))]

vectorstore = Chroma.from_texts(
    texts=data["combined_for_embedding"].tolist(),
    metadatas=metadata,
    ids=ids,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Drop entries that are no longer in the CSV, including the random-id entries
# written by older versions of this script. Done last, so a failed build keeps them.
stale_ids = sorted(set(vectorstore.get(include=[])["ids"]) - set(ids))
for start in range(0, len(stale_ids), 1000):
    vectorstore.delete(ids=stale_ids[start:start + 1000])


print("✅Done! The Chroma vector store has been created and saved.")
