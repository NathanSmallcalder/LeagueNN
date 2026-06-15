import random

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, log_loss
import joblib

# CONFIG
DATA_DIR = 'archive'
OUTPUT_DIR = '.'
MINUTES_TO_TRAIN = [10, 15, 20, 25]
SEED = 42

# REPRODUCIBILITY
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# 1. DATA INGESTION
print("Loading data...")
df_matches = pd.read_csv(f'{DATA_DIR}/matches.csv')
df_players = pd.read_csv(f'{DATA_DIR}/processed_summoner_data.csv')
df_intervals = pd.read_csv(f'{DATA_DIR}/intervals.csv')

# 2. RELATIONAL PRE-PROCESSING
print("Merging and cleaning...")
df = df_intervals.merge(df_players, left_on='player_id', right_on='id', suffixes=('', '_drop'))
df = df.merge(df_matches, on='match_id', suffixes=('', '_match_drop'))

# Remove 'Banned' columns early to save memory
ban_cols = [c for c in df.columns if '_is_banned' in c]
df = df.drop(columns=ban_cols)

# target encoding: 0 = Blue Win, 1 = Red Win
df['winning_team'] = df['winning_team'].replace({100: 0, 200: 1})

# 3. DUMMY ENCODING
print("Encoding champion identities...")
df = pd.get_dummies(df, columns=['champion'], dtype=int)

# 4. MATCH-WIDE VECTORIZATION
print("Pivoting to Match-Wide format...")

# Map players to slots: 0-4 (Blue), 5-9 (Red)
role_order = {'TOP': 0, 'JUNGLE': 1, 'MIDDLE': 2, 'BOTTOM': 3, 'UTILITY': 4}
df['slot'] = df['role'].map(role_order).fillna(0).astype(int)
df.loc[df['team_id'] == 200, 'slot'] += 5

# Team indicator for pivoting per-team objective stats (0 = Blue, 1 = Red)
df['team'] = (df['team_id'] == 200).astype(int)

# index_cols are truly match-minute-level and constant across all 10 player rows
index_cols = ['match_id', 'minute', 'winning_team']

# player_level_stats are the 'Values' - they get split 10 ways (_0 to _9)
player_level_stats = ['total_gold', 'xp', 'level', 'kills', 'deaths', 'assists', 'cs', 'jungle_cs']
champ_cols = [c for c in df.columns if c.startswith('champion_')]
player_level_stats.extend(champ_cols)

df_players_wide = df.pivot_table(
    index=[c for c in index_cols if c in df.columns],
    columns='slot',
    values=player_level_stats,
    aggfunc='first'
).fillna(0)

# Flatten MultiIndex: ('total_gold', 0) -> 'total_gold_0'
df_players_wide.columns = [f'{col}_{int(slot)}' for col, slot in df_players_wide.columns]

# team_level_stats vary by team (each player's row carries their own team's objective
# counts), so they're pivoted separately on the team indicator -> _blue / _red columns
team_level_stats = [c for c in [
    'team_kills', 'team_inhibitors', 'team_towers',
    'team_dragons', 'team_barons', 'team_void_grubs', 'team_heralds'
] if c in df.columns]

df_teams_wide = df.pivot_table(
    index=[c for c in index_cols if c in df.columns],
    columns='team',
    values=team_level_stats,
    aggfunc='first'
).fillna(0)
df_teams_wide.columns = [f'{col}_{"blue" if side == 0 else "red"}' for col, side in df_teams_wide.columns]

df_wide = df_players_wide.join(df_teams_wide).reset_index()

# 5. MACRO FEATURE ENGINEERING
print("Engineering macro-objective features...")

# Lane Gaps (Direct Opponent Differentials)
for i in range(5):
    df_wide[f'gold_diff_lane_{i}'] = df_wide[f'total_gold_{i}'] - df_wide[f'total_gold_{i+5}']
    df_wide[f'xp_diff_lane_{i}'] = df_wide[f'xp_{i}'] - df_wide[f'xp_{i+5}']

# Soul Point Logic: either team sitting at 3+ dragons signals a game-ending objective
if 'team_dragons_blue' in df_wide.columns and 'team_dragons_red' in df_wide.columns:
    df_wide['at_soul_point'] = ((df_wide['team_dragons_blue'] >= 3) | (df_wide['team_dragons_red'] >= 3)).astype(int)

# Total gold differential (Blue - Red), derived from the per-slot pivoted columns
blue_gold = sum(df_wide[f'total_gold_{i}'] for i in range(5))
red_gold = sum(df_wide[f'total_gold_{i}'] for i in range(5, 10))
df_wide['total_gold_diff'] = blue_gold - red_gold

df_wide['jungle_gap'] = df_wide['jungle_cs_1'] - df_wide['jungle_cs_6']


# 6. MODEL DEFINITION
class LoLNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024), # Increased width for high feature count
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob),
    }


def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, device, tag, epochs=30, patience=5):
    model = LoLNet(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005) # Slower LR for complex features
    criterion = nn.BCELoss()
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=256, shuffle=True)

    ckpt_path = f'{OUTPUT_DIR}/lol_model_{tag}.pth'
    best_val_logloss = float('inf')
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        for b_X, b_y in train_loader:
            b_X, b_y = b_X.to(device), b_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(b_X), b_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = model(X_val.to(device)).cpu().numpy()
        val_logloss = log_loss(y_val.numpy().ravel(), val_probs.ravel(), labels=[0, 1])

        if val_logloss < best_val_logloss:
            best_val_logloss = val_logloss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"  [{tag}] Early stopping at epoch {epoch} (best val log-loss: {best_val_logloss:.4f})")
                break

    # Reload best checkpoint and evaluate ONCE on the held-out test set
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    with torch.no_grad():
        test_probs = model(X_test.to(device)).cpu().numpy()

    metrics = compute_metrics(y_test.numpy(), test_probs)

    return metrics, model


# Feature Selection for Scaling
keywords = ['gold', 'xp', 'cs', 'level', 'kills', 'deaths', 'diff', 'team_']
continuous_cols = [c for c in df_wide.columns if any(x in c.lower() for x in keywords)]

# Champion one-hot columns in the pivoted (wide) frame, e.g. 'champion_Aatrox_0'
champ_cols_wide = [c for c in df_wide.columns if c.startswith('champion_')]

# 7. TRAINING LOOP
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

results = []

for target_min in MINUTES_TO_TRAIN:
    df_m = df_wide[df_wide['minute'] == target_min].copy()
    if len(df_m) < 50: continue

    print(f"\n--- Training Phase: {target_min} Minutes ---")

    # Grouped 70/15/15 split by match_id (no leakage between train/val/test)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trainval_idx, test_idx = next(gss1.split(df_m, groups=df_m['match_id']))
    trainval_df, test_df = df_m.iloc[trainval_idx].copy(), df_m.iloc[test_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    train_idx, val_idx = next(gss2.split(trainval_df, groups=trainval_df['match_id']))
    train_df, val_df = trainval_df.iloc[train_idx].copy(), trainval_df.iloc[val_idx].copy()

    # Raw (pre-scaling) gold diff for the gold-lead heuristic - scaling centers on the
    # training mean, which would distort the "more gold -> predicted winner" sign check.
    gold_diff_test_raw = test_df['total_gold_diff'].values.copy()

    scaler = StandardScaler()
    train_df[continuous_cols] = scaler.fit_transform(train_df[continuous_cols])
    val_df[continuous_cols] = scaler.transform(val_df[continuous_cols])
    test_df[continuous_cols] = scaler.transform(test_df[continuous_cols])
    joblib.dump(scaler, f'{OUTPUT_DIR}/scaler_{target_min}m.pkl')

    # Drop non-feature columns
    drop_cols = ['winning_team', 'match_id', 'minute']
    feature_cols = train_df.drop(columns=drop_cols).columns

    X_train_raw = train_df.drop(columns=drop_cols).values.astype('float32')
    y_train_raw = train_df['winning_team'].values.astype('float32').reshape(-1, 1)
    X_val_raw = val_df.drop(columns=drop_cols).values.astype('float32')
    y_val_raw = val_df['winning_team'].values.astype('float32').reshape(-1, 1)
    X_test_raw = test_df.drop(columns=drop_cols).values.astype('float32')
    y_test_raw = test_df['winning_team'].values.astype('float32').reshape(-1, 1)

    X_train, y_train = torch.tensor(X_train_raw), torch.tensor(y_train_raw)
    X_val, y_val = torch.tensor(X_val_raw), torch.tensor(y_val_raw)
    X_test, y_test = torch.tensor(X_test_raw), torch.tensor(y_test_raw)

    # --- Main model: full feature set (continuous + champion one-hots) ---
    nn_full_metrics, _ = train_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test, device, tag=f'{target_min}m'
    )

    # --- Diagnostic: continuous features only (drop champion one-hots) ---
    continuous_only_mask = ~feature_cols.isin(champ_cols_wide)
    X_train_cont = torch.tensor(X_train_raw[:, continuous_only_mask])
    X_val_cont = torch.tensor(X_val_raw[:, continuous_only_mask])
    X_test_cont = torch.tensor(X_test_raw[:, continuous_only_mask])

    nn_cont_metrics, _ = train_and_evaluate(
        X_train_cont, y_train, X_val_cont, y_val, X_test_cont, y_test, device, tag=f'{target_min}m_continuous'
    )

    # --- Baseline: logistic regression on the same (full) feature set ---
    logreg = LogisticRegression(max_iter=5000, random_state=SEED)
    logreg.fit(X_train_raw, y_train_raw.ravel())
    logreg_probs = logreg.predict_proba(X_test_raw)[:, 1]
    logreg_metrics = compute_metrics(y_test_raw, logreg_probs)

    # --- Baseline: domain heuristic (team with higher total gold wins) ---
    heuristic_pred = (gold_diff_test_raw < 0).astype(int)  # Red gold lead -> predict Red win (1)
    heuristic_metrics = {
        'accuracy': accuracy_score(y_test_raw.ravel(), heuristic_pred),
        'precision': precision_score(y_test_raw.ravel(), heuristic_pred),
        'recall': recall_score(y_test_raw.ravel(), heuristic_pred),
        'f1': f1_score(y_test_raw.ravel(), heuristic_pred),
        'roc_auc': roc_auc_score(y_test_raw.ravel(), -gold_diff_test_raw),
    }

    results.append({
        'minute': target_min,
        'NN_full_acc': nn_full_metrics['accuracy'],
        'NN_full_precision': nn_full_metrics['precision'],
        'NN_full_recall': nn_full_metrics['recall'],
        'NN_full_f1': nn_full_metrics['f1'],
        'NN_full_auc': nn_full_metrics['roc_auc'],
        'NN_continuous_acc': nn_cont_metrics['accuracy'],
        'NN_continuous_f1': nn_cont_metrics['f1'],
        'NN_continuous_auc': nn_cont_metrics['roc_auc'],
        'LogReg_acc': logreg_metrics['accuracy'],
        'LogReg_precision': logreg_metrics['precision'],
        'LogReg_recall': logreg_metrics['recall'],
        'LogReg_f1': logreg_metrics['f1'],
        'LogReg_auc': logreg_metrics['roc_auc'],
        'GoldLead_acc': heuristic_metrics['accuracy'],
        'GoldLead_precision': heuristic_metrics['precision'],
        'GoldLead_recall': heuristic_metrics['recall'],
        'GoldLead_f1': heuristic_metrics['f1'],
        'GoldLead_auc': heuristic_metrics['roc_auc'],
    })

    print(f"  NN (full):       acc={nn_full_metrics['accuracy']:.2%}  precision={nn_full_metrics['precision']:.4f}  "
          f"recall={nn_full_metrics['recall']:.4f}  f1={nn_full_metrics['f1']:.4f}  auc={nn_full_metrics['roc_auc']:.4f}")
    print(f"  NN (continuous): acc={nn_cont_metrics['accuracy']:.2%}  f1={nn_cont_metrics['f1']:.4f}  "
          f"auc={nn_cont_metrics['roc_auc']:.4f}")
    print(f"  LogReg:          acc={logreg_metrics['accuracy']:.2%}  precision={logreg_metrics['precision']:.4f}  "
          f"recall={logreg_metrics['recall']:.4f}  f1={logreg_metrics['f1']:.4f}  auc={logreg_metrics['roc_auc']:.4f}")
    print(f"  Gold-lead:       acc={heuristic_metrics['accuracy']:.2%}  precision={heuristic_metrics['precision']:.4f}  "
          f"recall={heuristic_metrics['recall']:.4f}  f1={heuristic_metrics['f1']:.4f}  auc={heuristic_metrics['roc_auc']:.4f}")

comparison_df = pd.DataFrame(results)
print("\n=== Per-Minute Comparison Table ===")
print(comparison_df.to_string(index=False))
comparison_df.to_csv(f'{OUTPUT_DIR}/comparison_table.csv', index=False)
