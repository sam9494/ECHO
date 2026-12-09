-- v5a (DECISIONS.md P1-40): who speaks where inside a keynote chunk, from speaker diarization and a voiceprint.
-- [[word index, "jensen-huang" | "other"], ...]: the speaker from that word on. NULL: not diarized (PDF chunks
-- carry their speaker in speaker_id already). Text, ids and embeddings are not changed.
ALTER TABLE chunks ADD COLUMN speakers jsonb;
