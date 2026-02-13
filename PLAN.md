# Option 1: Semantic Image Search – Implementation Plan

## Project overview

Build a minimal "Google Photos–style" app: user uploads or loads images, indexes them into a vector store, then searches by natural-language text and sees a grid of matching images. All local (no API keys). Target: working end-to-end in ~2 hours with two partners.

---

## Tech stack

| Layer          | Choice                       | Purpose                                                     |
| -------------- | ---------------------------- | ----------------------------------------------------------- |
| UI             | Streamlit                    | Single Python app: upload, index, search, grid of images    |
| Embeddings     | sentence-transformers (CLIP) | One model for both image and text vectors in the same space |
| Vector DB      | Chroma                       | In-memory index; add vectors and query by vector            |
| Image handling | Pillow (PIL)                 | Load and preprocess images for the model                    |

**Single language:** Python 3.9+. No separate frontend/backend processes.

---

## Core architecture

```mermaid
flowchart TB
  subgraph ui [Streamlit UI]
    Upload[Upload or load images]
    IndexBtn[Index button]
    SearchBox[Search text input]
    SearchBtn[Search button]
    Grid[Results grid]
  end

  subgraph partner_b [Partner B]
    App[app.py]
  end

  subgraph partner_a [Partner A]
    Embed[embedding.py]
    VecStore[vector_store.py]
  end

  subgraph external [Libraries]
    CLIP[CLIP model]
    Chroma[(Chroma in-memory)]
  end

  Upload --> App
  IndexBtn --> App
  App --> Embed
  Embed --> CLIP
  Embed --> VecStore
  VecStore --> Chroma

  SearchBox --> App
  SearchBtn --> App
  App --> Embed
  App --> VecStore
  VecStore --> Chroma
  App --> Grid
```

**Data flow:**

1. **Index:** Images (files or bytes) → `embedding.py` (image → vector) → `vector_store.py` (add to Chroma with id/metadata).
2. **Search:** Query text → `embedding.py` (text → vector) → `vector_store.py` (query Chroma) → list of image ids/paths → Streamlit displays them in a grid.

---

## User journey

1. **Open app** – User runs `streamlit run app.py` and sees the app in the browser.
2. **Add images** – User either uploads files via Streamlit file uploader or (if implemented) points to a folder and clicks "Load images." Images appear in a simple list or "ready to index" state.
3. **Index** – User clicks "Index images." App embeds each image and adds vectors to Chroma. A message confirms how many were indexed.
4. **Search** – User types a query (e.g. "beach sunset," "dog," "birthday cake") and clicks "Search." App embeds the query, runs nearest-neighbor search, and shows the top-k images (e.g. 6 or 9) in a grid.
5. **Repeat search** – User can run new queries without re-indexing (until the app is restarted; then re-index if using no persistence).

---

## Repository structure

```
semantic-search/
  README.md
  requirements.txt
  app.py              # Partner B: Streamlit UI
  embedding.py        # Partner A: CLIP load, embed_image, embed_text
  vector_store.py     # Partner A: Chroma init, add_images, search
  .env.example        # Optional (e.g. for future API keys)
```

No separate folders required for the minimal version.

---

## Partner A: Embeddings + vector store

**Owns:** `embedding.py`, `vector_store.py`.

### embedding.py

- **Responsibility:** Load the CLIP model once; expose `embed_image` and `embed_text` so the rest of the app gets vectors in the same space.
- **Key pieces:**
  - Use `sentence_transformers.SentenceTransformer` with a CLIP model id, e.g. `clip-ViT-B-32` or `sentence-transformers/clip-ViT-B-32`.
  - `embed_image(images)` – accept a list of PIL Images (or one); return a numpy array of shape `(n, dim)`. Use `model.encode(images)` (or loop if the API expects one image at a time).
  - `embed_text(text: str)` – return a 1D array (or shape `(1, dim)` depending on what vector_store expects). Use `model.encode([text])` and squeeze to vector.
  - Lazy-load the model on first use to avoid slow startup if the UI loads first.

### vector_store.py

- **Responsibility:** Create and hold a Chroma collection; add image vectors with metadata (e.g. path or id); query by vector and return matching ids/metadata.
- **Key pieces:**
  - Use `chromadb.Client()` with no persistent path (or `persist_directory=None`) for in-memory only.
  - Create one collection, e.g. `collection = client.get_or_create_collection("images", metadata={"description": "image embeddings"})`. Use the same `embedding_function` if Chroma is configured to compute embeddings, or pass precomputed vectors; for clarity, **Partner A can pass precomputed vectors** from `embedding.py` so Chroma only does storage and search.
  - `add_images(ids, embeddings, metadatas)` – ids = list of strings (e.g. path or uuid), embeddings = numpy array from `embedding.embed_image`, metadatas = list of dicts (e.g. `{"path": path}`). Call `collection.add(ids=..., embeddings=..., metadatas=...)`.
  - `search(query_embedding, top_k=9)` – call `collection.query(query_embeddings=[query_embedding], n_results=top_k)` and return ids and/or metadatas so the UI can resolve to image paths for display.
  - Expose a way to know if the index is empty (e.g. `collection.count() == 0`) so the UI can show "Index first" when appropriate.

**Integration contract for Partner B:**  
Partner B will call `embedding.embed_image(images)`, `embedding.embed_text(query)`, `vector_store.add_images(...)`, and `vector_store.search(embedding.embed_text(query), top_k=9)`.

---

## Partner B: Streamlit UI

**Owns:** `app.py`.

- **Responsibility:** Layout, file upload, "Index" and "Search" actions, display of results; call Partner A's functions.
- **Key pieces:**
  - **State:** Use `st.session_state` to hold: list of image bytes/paths (or PIL Images) for "current batch," and optionally the number of indexed images so you can show "Indexed N images."
  - **Upload / load:** File uploader (`st.file_uploader`) for images (type `image/*`). On upload, append to session state. Optionally a text input for "folder path" + "Load" to load from disk (e.g. first 20 images) for testing.
  - **Index:** Button "Index images." When clicked: take images from session state, convert to PIL if needed, call `embedding.embed_image(images)`, generate ids (e.g. indices or paths), call `vector_store.add_images(ids, embeddings, metadatas)`. Show success message.
  - **Search:** Text input + "Search" button. On click: call `embedding.embed_text(query)`, then `vector_store.search(query_vector, top_k=9)`. Get back ids/metadatas; resolve to image paths or in-memory images (if you stored path in metadata, load from path; if you stored bytes, you may need to store image bytes in session state keyed by id for display). Display results in a grid using `st.columns()`: e.g. 3 columns, each with `st.image(img)` for 3 images per row.
  - **Edge cases:** If no images uploaded, disable or warn on Index. If index is empty (vector_store has 0 documents), show "Index images first" when user tries Search.
  - **Streamlit run:** Entrypoint is `streamlit run app.py`; document in README.

**Integration with Partner A:**  
Import `embedding` and `vector_store`; call the contract above. Agree on metadata shape (e.g. `{"path": str}` or `{"index": int}` and keep image list in session state by index).

---

## requirements.txt

- `streamlit`
- `chromadb`
- `sentence-transformers`
- `Pillow`
- `numpy`

(Exact versions can be left unpinned for the prototype or pinned to current stable.)

---

## Division of labor summary

| Partner | Files                         | Main tasks                                                                                                                                                                |
| ------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A       | embedding.py, vector_store.py | CLIP model load; embed_image / embed_text; Chroma client and collection; add_images; search; expose "is index empty?"                                                     |
| B       | app.py                        | Streamlit layout; upload/load images; Index button → call A's embed + add; Search box + button → call A's embed_text + search; grid display; session state and edge cases |

**Handoff:** Agree on function signatures and metadata format (e.g. id = path string, metadata = `{"path": path}`) so B can display images from search results.

---

## Running the app

1. Clone repo; `cd semantic-search`.
2. `pip install -r requirements.txt`.
3. (Optional) Add a few sample images in a folder or prepare to upload.
4. `streamlit run app.py`; open the URL in the browser.
5. Upload or load images → Index → Search by text.

---

## Optional: persistence (if time allows)

Partner A can add an optional persistent Chroma store: e.g. `chromadb.PersistentClient(path="./chroma_db")` and use a fixed collection name. Then the index survives restarts; Partner B can show "N images indexed" on load by calling `vector_store.count()` or similar. Not required for the 2-hour MVP.

---

## Testing the flow

- Use 5–10 diverse images (people, nature, food, objects).
- Index once; then run queries like "dog," "outdoor," "food," "person." Confirm the grid updates and results are semantically plausible.
- Restart the app and confirm re-indexing is required (no persistence).
