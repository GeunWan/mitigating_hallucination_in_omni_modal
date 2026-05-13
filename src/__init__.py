"""Omni-modal LLM hallucination benchmark (Qwen2.5-Omni).

Tasks: ASR, S2TT, SER, VSC.
Each task exposes a unified sample interface so a single inference loop,
metric evaluator, and hallucination analyzer runs across all four.
"""
