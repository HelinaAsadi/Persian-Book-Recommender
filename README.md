# Persian Book Semantic Recommender
**An interactive book recommender that makes book suggestions based on users query(an explanation about the kind of book they want to read), and allows filtering to receive recommendations with specific book categories and vibes.**
<br />
<br />
The projects includes 4 main components:
1. Preprocessing data; checking for missing values and redundant attributes, feature creation(tagged-descriptions)
2. Creating 384 dimensional sentence embeddings for book descriptions and saving them in a chroma vector database. Using similarity search (Nearest Neighbors with k=50 and cosine similarity) to find book recommendations in the vector database that match user query.
4. Using text xlassification to do sentiment analysis and label each book with its corresponding tone/vibe.
5. Integrating semantic similarity, category classification, and sentiment signals into an interactive Gradio interface for book exploration.<br />
<br />
<img width="940" height="574" alt="image" src="https://github.com/user-attachments/assets/5158683c-4241-4ad5-a695-fdb5bb1549eb" />

<img width="940" height="516" alt="image" src="https://github.com/user-attachments/assets/bc9f0dc8-a59d-4f5e-bb07-11cccaa7b9bf" />




Dataset: [Persian Books dataset from Kaggle](https://www.kaggle.com/datasets/saeedtqp/persian-books-dataset)  

Models:
- [Multi-Lingual Sentence Transformers Model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [Model for Sentiment Analysis](https://huggingface.co/HooshvareLab/bert-fa-base-uncased-sentiment-snappfood)
  
**See full documentation in Persian [here](https://drive.google.com/file/d/1StfVkdyf_PkqDVS1jfL2jG94xLstAOOv/view?usp=drive_link).**
