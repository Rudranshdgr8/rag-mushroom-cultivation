# Domain-Specific RAG System: Rare Mushroom Cultivation

This project implements a Retrieval-Augmented Generation (RAG) system specialized in answering questions regarding the cultivation of rare and exotic mushrooms. It includes an extraction and evaluation framework.

## 🍄 Domain Chosen & Dataset

**Domain:** Rare Mushroom Cultivation  
**Why:** Cultivating different types of mushrooms requires incredibly specific parameters regarding temperature, substrate, lighting, and humidity. It is an excellent use case for a small-scale, precise knowledge base that an LLM would normally conflate or hallucinate without a retrieval component.

To simulate domain documents, we created `5` text files outlining the parameters for these species: Pink Oyster, Lion's Mane, Reishi, Cordyceps militaris, and Maitake. The dataset is located in the `data/` directory.

We also created `12` specific Question-Answer pairs to test the accuracy of our retrieval and generation pipelines. These can be found in `qa_pairs.json`.

## 🏗️ RAG Pipeline Design

Our RAG system is constructed using the following components:

1. **Chunking Strategy**: 
   - **Langchain's RecursiveCharacterTextSplitter**.
   - **Chunk Size:** 500 characters. 
   - **Overlap:** 50 characters. 
   - *Why:* The documents are quite short but contain dense technical steps. Small chunking sizes ensure highly concentrated and relevant context is pulled, and overlap prevents steps (e.g., temperatures acting on substrates) from getting cut midway.

2. **Embedding Model**: 
   - `sentence-transformers/all-MiniLM-L6-v2`. 
   - *Why:* It's incredibly fast, free, computes locally without needing API calls, and handles semantic similarity for small chunks extremely efficiently.

3. **Retrieval Strategy & Vector Store**: 
   - **FAISS (Facebook AI Similarity Search)**. 
   - Uses `top-k = 3` retrieval. 
   - *Why:* FAISS is an easy, memory-efficient local vector store. Retrieving 3 chunks provides enough context from potentially distributed parameters across one or two files without overwhelming the max token window.

4. **Generation LLM**:
   - `OpenAI gpt-3.5-turbo` using the ChatOpenAI Langchain wrapper. A prompt explicitly directs the assistant to ground its facts solely in the provided context for accurate answering.

## 🧪 Evaluation Framework

To determine the success of our RAG application, we utilize `evaluate.py`, which systematically calls the pipeline for each question in `qa_pairs.json` and evaluates the performance across two key perspectives:

### Quantitative Metrics
1. **Cosine Similarity of Embeddings:** 
   - Using our `all-MiniLM-L6-v2` transformer, we embed the generated response and the expected answer and compare the numerical direction. Highly similar meaning output scores closer to 1.0.
2. **ROUGE-L Score:** 
   - Measures exact keyword and phrase sequence similarity. 

### Qualitative Rubric (Human-in-the-Loop)
Because wording can vary while factual accuracy remains correct (meaning ROUGE might under-evaluate), a `.csv` rubric (`evaluation_results.csv`) is automatically generated containing the Expected Answer, the Generated Answer, and two empty columns: `Qualitative_Score (1-5)` and `Qualitative_Notes`.
A human evaluator assigns a score from 1-5 to judge coherence, completeness, and factual correctness.

## 🚀 How to Run

1. **Setup Environment**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Export API Key**:
   ```bash
   # Windows (Powershell)
   $env:OPENAI_API_KEY="your_api_key_here"
   # Linux/Mac
   export OPENAI_API_KEY="your_api_key_here"
   ```
3. **Run Pipeline (Quick Test)**:
   ```bash
   python rag_pipeline.py
   ```
   *This loads the documents and asks a sample question.*
4. **Run Evaluation**:
   ```bash
   python evaluate.py
   ```
   *This iteratively tests all QA pairs, prints out average similarity scores, and generates the `evaluation_results.csv` Qualitative rubric.*

## 💡 Challenges and Lessons Learned
- **Challenge:** Ensuring the LLM doesn't fall back to its pre-trained knowledge if the retrieved chunk misses some details.
- **Lesson:** Explicitly adding "If the answer is not contained in the context, say that you don't know" in the system prompt significantly reduced hallucinations, acting as a strict grounding guardrail.
- **Challenge:** ROUGE scores were occasionally low despite good answers due to phrasing differences.
- **Lesson:** Utilizing embedding-oriented cosine similarity proved far more robust when comparing the generated string semantic meaning to the expected baseline meaning.
