1. 11,681 tech postings over 16 days; the busiest day had 3,598 postings.
2. Only 30% of postings show any salary, so salary analysis covers a minority of postings and imputation (notebook 06) needs care.
3. Salary is shown most often for TEMPORARY (51%) and least often for VOLUNTEER (8%): missingness depends on work type, so it is not missing completely at random.
4. The most common pay period is YEARLY (69% of postings with a salary); hourly pay is 30%, so converting units matters.
5. 58 salaries fall outside $10k-$1M after conversion and 1 are not in USD; both are removed in cleaning.
6. 0 duplicate job IDs and 6 descriptions under 50 characters need removing.
7. 28% of postings explicitly allow remote work.
8. Median description length is 3,009 characters, long enough for text mining and embeddings.
9. max_salary and min_salary are missing together in 72.4% of rows, so they come from the same unfilled part of the posting form.