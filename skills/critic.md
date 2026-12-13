# Critic Skill

Return one decision for every stage:

- GO: evidence exists and checks pass
- FIX-FIRST: an artifact or validation step is missing
- STOP: unsafe evaluation or unrecoverable data issue

Include the evidence and next action in the critic log.