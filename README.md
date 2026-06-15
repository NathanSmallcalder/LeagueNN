# LeagueNN

Title: League of Legends Mid-Game Win Predictor

### Project Objective

Predicting the winner of a League of Legends match isn't hard at 30 minutes, but it's incredibly volatile at 10 minutes. This project uses deep learning to model the shifting probability of victory across 5 distinct time intervals (5, 10, 15, 20, and 25 minutes).

By engineering features that capture relative lane leads and objective momentum, the model achieves over 82% accuracy in the late game.

## Key Features
- Lane-Specific Differentials: Calculates gold/XP leads per role (Mid-diff, Top-diff) to weight carry-roles higher.
- Soul Proximity Logic: Engineered a binary flag for "Soul Point" to capture game-ending objective pressure.


### The Data Pipeline

The raw data consists of 1.6M player snapshots. The core challenge was transforming individual player data into a match-centric vector while preserving the competitive context (who is winning against whom).
Pivoting Strategy: Transformed long-form player data into a wide-format match state where slots 0-4 are the Blue Team and 5-9 are the Red Team.
High-Cardinality Champions: One-Hot Encoded 160+ champions, allowing the model to learn specific power-spike timings (e.g., Draven's early pressure vs. Kayle's scaling).

Feature Engineering:
- Role Gold/XP: Calculated the direct difference between opposing laners (Top vs. Top, etc.).
- Soul Proximity: A binary flag for teams sitting at 3 dragons, signaling a "Game-Ending Condition.
- Gold Share: Measuring how much of a team's total gold is concentrated on carry roles.
        
## Results
Evaluated on a held-out test set (grouped 70/15/15 split by match_id, no train/test leakage), benchmarked per-minute against logistic regression and a gold-lead heuristic baseline.

| Minute | NN (full) Acc / AUC | LogReg Acc / AUC | Gold-lead Acc / AUC |
|--------|----------------------|------------------|---------------------|
| 10     | 69.7% / 0.770        | 70.1% / 0.774    | 67.9% / 0.748       |
| 15     | 77.2% / 0.850        | 77.4% / 0.851    | 74.4% / 0.829       |
| 20     | 78.8% / 0.875        | 79.2% / 0.878    | 77.3% / 0.854       |
| 25     | 82.3% / 0.911        | 82.7% / 0.912    | 81.2% / 0.897       |

 The neural network does not outperform a plain logistic regression on the same features at any minute - LogReg matches or slightly exceeds it across the board. A diagnostic run with the ~1,700 champion one-hot features removed (continuous features only) scores within ~1 point of the full model, so champion identity adds little. The gold-lead heuristic alone gets within 1-3 points of both models, meaning most of the predictive signal is the team gold differential. Full breakdown in `comparison_table.csv`.
