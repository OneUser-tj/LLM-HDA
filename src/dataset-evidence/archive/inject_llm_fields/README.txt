归档：LLM 字段补全 + 直接注入模型（2026-12-03）

配置：HGHDA_cold_llm.conf（herb.attribute.setup=on -file herb_text_embedding_enriched-64.txt）
结果：dataset-evidence 冷启动 5 折（seed 42）
  AUROC 0.7305 / AUPRC 0.6920 / Precision@0.5 0.7047 / Recall@0.5 0.5459 / Best F1 0.7198

文件说明：
  herb_texts_enriched.tsv              LLM 补全后的六字段文本（568 行，行序=模型药索引）
  herb_text_embedding_enriched-64.txt  bge-small-en + SVD 的 64 维向量（全部非零）
  herb_sim_enriched_knn10.txt          由该向量构建的 kNN 相似图（通道用，注入不用）
  herb_llm_cache_fields.json           DeepSeek 原始响应缓存（deepseek-chat, T=0.2）
  herb_llm_filled.json                 逐药审计：哪些字段是 LLM 补的（539 药 / 1409 字段）
  learned_embeddings/                  该次训练 5 折输出的药/疾病表示（herbedge/diseaseedge）
