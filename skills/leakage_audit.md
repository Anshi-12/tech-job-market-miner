# Leakage Audit Worker Skill

Check for:

- Target leakage
- Time leakage
- Group leakage
- Preprocessing leakage
- Shuffled-label leakage

Use only training data for preprocessing, model selection, and threshold selection. Treat every failed check as FIX-FIRST.