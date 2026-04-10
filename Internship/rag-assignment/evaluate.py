import json
import pandas as pd
from rouge_score import rouge_scorer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from rag_pipeline import RAGPipeline

def evaluate_rag():
    print("Loading RAG Pipeline...")
    pipeline = RAGPipeline()
    pipeline.ingest_documents()

    print("Loading QA Pairs...")
    with open("qa_pairs.json", "r") as f:
        qa_pairs = json.load(f)

    print("Loading Embedding Model for Evaluation...")
    eval_embedder = SentenceTransformer("all-MiniLM-L6-v2")
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

    results = []

    print(f"Evaluating {len(qa_pairs)} questions...")
    for item in qa_pairs:
        question = item["question"]
        expected = item["expected_answer"]
        
        # Get response from RAG
        response = pipeline.answer_question(question)
        generated = response["answer"]
        retrieved_contexts = response["context"]
        
        # Calculate Quantitative Metrics
        
        # 1. Cosine Similarity between expected and generated answer
        expected_emb = eval_embedder.encode([expected])
        generated_emb = eval_embedder.encode([generated])
        cos_sim = cosine_similarity(expected_emb, generated_emb)[0][0]
        
        # 2. ROUGE Score
        scores = scorer.score(expected, generated)
        rouge_l = scores['rougeL'].fmeasure
        
        # Qualitative Metric logic:
        # Humans will add their scores in a CSV. We provide an empty column.
        
        results.append({
            "Question": question,
            "Expected": expected,
            "Generated": generated,
            "Cosine_Similarity": round(cos_sim, 4),
            "ROUGE-L": round(rouge_l, 4),
            "Qualitative_Score (1-5)": "", # To be filled by human
            "Qualitative_Notes": ""       # To be filled by human
        })

    df = pd.DataFrame(results)
    
    # Save the full results and the qualitative rubric template
    df.to_csv("evaluation_results.csv", index=False)
    
    print("\n--- Evaluation Summary ---")
    print(f"Average Cosine Similarity: {df['Cosine_Similarity'].mean():.4f}")
    print(f"Average ROUGE-L: {df['ROUGE-L'].mean():.4f}")
    print("\nEvaluation results saved to 'evaluation_results.csv' for qualitative human review.")
    
    # Print the top 3 rows for quick display
    print("\nSample Results (First 3 QAs):")
    print(df[["Question", "Cosine_Similarity", "ROUGE-L"]].head(3))

if __name__ == "__main__":
    evaluate_rag()
