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
```
  Training for Minute: 5
  Epoch 0 | Val Acc: 62.02%
  Epoch 5 | Val Acc: 62.35%
  Epoch 10 | Val Acc: 62.37%
  
  Training for Minute: 10
  Epoch 0 | Val Acc: 68.88%
  Epoch 5 | Val Acc: 69.36%
  Epoch 10 | Val Acc: 69.40%
  
  Training for Minute: 15
  Epoch 0 | Val Acc: 75.47%
  Epoch 5 | Val Acc: 76.16%
  Epoch 10 | Val Acc: 75.82%
  
  Training for Minute: 20
  Epoch 0 | Val Acc: 77.81%
  Epoch 5 | Val Acc: 78.78%
  Epoch 10 | Val Acc: 78.31%
  
  Training for Minute: 25
  Epoch 0 | Val Acc: 81.47%
  Epoch 5 | Val Acc: 81.80%
  Epoch 10 | Val Acc: 82.33%
```
