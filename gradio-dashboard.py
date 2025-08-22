import gradio as gr

import pandas as pd
import numpy as np



import re

from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings



embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


persian_books = pd.read_csv("persian_books_cleaned.csv")

persian_books["cover"] = persian_books["coveruri"]  # or rename for clarity
persian_books["cover"] = np.where(
    persian_books["cover"].isna(),
    "cover-not-found.jpg",
    persian_books["cover"],
)


tagged_description_documents = TextLoader("tagged_description.txt", encoding="utf-8").load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0, separator="\n")
description_documents = text_splitter.split_documents(tagged_description_documents)

db_books = Chroma.from_documents(
    description_documents,
    embedding=embedding_model
)



def safe_extract_book_id(text):
    text = text.strip('"').strip()
    first_token = text.split()[0]
    if re.match(r"^\d+$", first_token):  # only digits
        return int(first_token)
    return None


def retrieve_semantic_recommendations(
        query : str,
        category : str = None,
        tone : str = None,
        initial_top_k : int=50,
        final_top_k : int=16
) -> pd.DataFrame:

    recoms = db_books.similarity_search(query, k=initial_top_k)
    # books_list = [int(recom.page_content.strip('"').split()[0]) for recom in recoms]
    books_list = []
    for recom in recoms:
        book_id = safe_extract_book_id(recom.page_content)
        if book_id is not None:
            books_list.append(book_id)
    book_recoms = persian_books[persian_books["book_id"].isin(books_list)].head(final_top_k)

    if category == "همه" :
        book_recoms = book_recoms.head(final_top_k)

    elif category == "رمان" :
        book_recoms = book_recoms[book_recoms["categories"] == category].head(final_top_k)

    elif category == "کودک و نوجوان" :
        book_recoms = book_recoms[book_recoms["categories"] == category].head(final_top_k)

    elif category == "داستان کوتاه" :
        book_recoms = book_recoms[book_recoms["categories"] == category].head(final_top_k)

    elif category == "شعر معاصر" :
        book_recoms = book_recoms[book_recoms["categories"] == category].head(final_top_k)

    elif category == "شعر کهن" :
        book_recoms = book_recoms[book_recoms["categories"] == category].head(final_top_k)


    return book_recoms




def recommend_books(
        query: str,
        category: str,
        tone: str
):
    recommendations = retrieve_semantic_recommendations(query, category, tone)
    results = []

    for _, row in recommendations.iterrows():
        description = row["description"]
        truncated_desc_split = description.split()
        truncated_description = " ".join(truncated_desc_split[:30]) + "..."

        if pd.isna(row["translator_name"]):
            authors_str = row["author_name"]
        else:
            authors_str = f"{persian_books["author_name"]} and {persian_books["translator_name"]}"

        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["cover"], caption))

    return results


categories = ["همه"] + ["رمان", "کودک و نوجوان", "داستان کوتاه", "شعر معاصر", "شعر کهن"]
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]



with gr.Blocks(theme = gr.themes.Ocean()) as dashboard:
    gr.Markdown("# Semantic book recommender")

    with gr.Row():
        user_query = gr.Textbox(label = "Please enter a description of a book:",
                                placeholder = "let's say:,A story about forgiveness")
        category_dropdown = gr.Dropdown(choices = categories, label = "Select a category:", value = "همه")
        tone_dropdown = gr.Dropdown(choices = tones, label = "Select an emotional tone:", value = "All")
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    output = gr.Gallery(label = "Recommended books", columns = 8, rows = 2)

    submit_button.click(fn = recommend_books,
                        inputs = [user_query, category_dropdown, tone_dropdown],
                        outputs = output)




if __name__ == "__main__":
    dashboard.launch()
