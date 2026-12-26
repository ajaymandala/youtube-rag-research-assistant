# Interview walkthrough

## 90-second demo
1. Start Streamlit and load the practice lessons.
2. Ask "What is supplier OTIF?" in offline mode.
3. Expand the first retrieved passage and show the source timestamp.
4. Ask an unrelated question: "What is the capital of Antarctica?" Show the abstention.
5. Explain how an available caption can link to a real video and why samples do not have fake links.

## Questions to practice
- **Why RAG instead of fine-tuning?** Retrieval lets us add transcripts without training; citations expose supporting evidence.
- **Why TF-IDF?** A small, explainable baseline that works without external model calls. Dense embeddings may improve semantic matches.
- **What is cosine similarity?** The normalized dot product of sparse document and question vectors.
- **Why chunk overlap?** Reduce boundary context loss; more overlap increases duplicates and index size.
- **How do you reduce hallucinations?** Retrieve evidence, treat it as untrusted, instruct the model to cite, validate citation IDs and abstain without evidence. Citation syntax is not factual verification.
- **How do you evaluate it?** Measure whether relevant evidence occurs in top-k results, test abstention, then separately assess answer grounding on a larger held-out dataset.
- **What breaks in production?** Video captions may be missing or blocked; lexical matching misses synonyms; session memory is temporary; API timeouts and rate limits need handling.

## Make it your own
Run the app locally. Add a permitted transcript related to your coursework, create five evaluation questions with expected passages, record results, and try different chunk sizes. Explain failures and improvements in your own words. Do not claim you personally implemented changes you have not done or validated.
