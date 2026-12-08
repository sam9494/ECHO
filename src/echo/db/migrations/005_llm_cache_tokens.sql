-- Prompt caching (DECISIONS.md P1-31): Anthropic's input_tokens counts only uncached input, so cached tokens
-- are logged on their own, priced at the cache prices in config/prices.yaml.
ALTER TABLE llm_calls ADD COLUMN cache_write_tokens integer NOT NULL DEFAULT 0;
ALTER TABLE llm_calls ADD COLUMN cache_read_tokens integer NOT NULL DEFAULT 0;
