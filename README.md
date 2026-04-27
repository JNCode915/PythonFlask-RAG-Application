# Simple Flask Project

This is a minimal Flask starter inside the `RAG` folder.

## Run

```powershell
cd RAG
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000/files` in your browser.

## What it does

- Index page lets you click on the link to upload file
- supporting various file formats such as .txt, .csv, .pdf, .doc
- After the file is uploaded, the file is chunkced, embedding model applied
- And stored to FAISS database
- A confirmation shows on the screen that the document is processed
- And the user can ask questions in simple english 
- based on the contents of the document
- And the LLM gives an appropriate response
