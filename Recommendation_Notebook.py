# Generated from: Recommendation_Notebook.ipynb
# Converted at: 2026-12-20T23:44:42.390Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # Recommender system with SVD (MovieLens 100K)
# 
# **Goal.** Represent users and movies by a small number of *latent factors* using a low-rank approximation of the users × items rating matrix $R$, and use it to predict ratings users have not given.
# 
# **Idea.** By the SVD, any $m\times n$ matrix can be written as $R = U\Sigma V^\top$. Keeping only the $k$ largest singular values gives
# 
# $$
# R_k = U_k \Sigma_k V_k^\top = \sum_{j=1}^{k} \sigma_j \, \mathbf{u}_j \mathbf{v}_j^\top ,
# $$
# 
# which (Eckart–Young) is the best rank-*k* approximation of *R* in the Frobenius norm. Row *a* of $U_k\Sigma_k$ is a *k*-dimensional profile of user *a*, row *i* of *V_k* is a profile of movie *i*, and the predicted rating is their inner product:
# 
# $$
# \hat r_{ai} = \sum_{j=1}^{k} U_{aj}\,\sigma_j\,V_{ij}.
# $$
# 
# **Plan.**
# 
# 1. Load MovieLens 100K and build R (943 x 1682).
# 2. Hold out 20% of the ratings as a test set.
# 3. Fill the missing entries of the training matrix with item (movie) means.
# 4. Compute the SVD once, reconstruct *R_k* for several *k*, predict the held-out ratings.
# 5. Compare the RMSE for each *k* with simple baselines.
# 6. Recommend movies for one user, and interpret the first latent factors.
# 
# *Reading:* A §9.4-9.5, L §7.4; Koren, Bell & Volinsky (2009), "Matrix Factorization Techniques for Recommender Systems", *IEEE Computer*.


# ## Setup


import os
import zipfile
import urllib.request

import numpy as np
import matplotlib.pyplot as plt

SEED = 42
TEST_FRACTION = 0.20
rng = np.random.default_rng(SEED)
np.set_printoptions(precision=3, suppress=True)

# ## 1. Data
# 
# **Source.** MovieLens 100K, collected by the GroupLens Research group (University of Minnesota) through the MovieLens website between September 1997 and April 1998: **100,000 ratings** (integers 1-5) from **943 users** on **1,682 movies**; every user rated at least 20 movies. <https://grouplens.org/datasets/movielens/100k/>. Reference: F. M. Harper and J. A. Konstan (2015), "The MovieLens Datasets: History and Context", *ACM TiiS* 5(4).
# 
# **Date of access:** 30 November 2026 (file `ml-100k.zip`).
# 
# **Size and variables.**
# 
# - `u.data`: 100,000 rows x 4 columns (tab-separated): `user id` (1-943), `item id` (1-1682), `rating` (integer 1-5).
# - `u.item`: 1,682 rows, one per movie (`|`-separated, Latin-1 encoded): id, title (with year), release date, video release date, IMDb URL, and 19 binary genre flags. Only the title and the genre flags are used.
# 
# **Preprocessing.** The ids are shifted to start at 0 so they can index NumPy arrays directly, and the ratings are converted to float. The data comes already clean from GroupLens: the next cells check that there are no missing values and no duplicated (user, movie) pairs, so nothing has to be dropped.


DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = "ml-100k"

if not os.path.exists(os.path.join(DATA_DIR, "u.data")):
    print("Downloading MovieLens 100K ...")
    urllib.request.urlretrieve(DATA_URL, "ml-100k.zip")
    with zipfile.ZipFile("ml-100k.zip") as z:
        z.extractall(".")
print("Files:", sorted(os.listdir(DATA_DIR)))

# Ratings: columns = user id, item id, rating, timestamp (ids start at 1)
data = np.loadtxt(os.path.join(DATA_DIR, "u.data"), dtype=np.int64)
user_idx = data[:, 0] - 1          # 0-based row index
item_idx = data[:, 1] - 1          # 0-based column index
ratings  = data[:, 2].astype(float)

n_users, n_items = user_idx.max() + 1, item_idx.max() + 1

# Movie titles and genres
GENRES = ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
          "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
          "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
titles = np.empty(n_items, dtype=object)
genre_flags = np.zeros((n_items, len(GENRES)), dtype=int)
with open(os.path.join(DATA_DIR, "u.item"), encoding="latin-1") as f:
    for line in f:
        parts = line.rstrip("\n").split("|")
        i = int(parts[0]) - 1
        titles[i] = parts[1]
        genre_flags[i] = [int(x) for x in parts[5:24]]

def genre_str(i):
    return ", ".join(g for g, flag in zip(GENRES, genre_flags[i]) if flag)

# Sanity checks on the raw data
pair_codes = user_idx * n_items + item_idx
print("duplicated (user, movie) pairs:", len(pair_codes) - len(np.unique(pair_codes)))
print("ratings outside 1-5:", int(np.sum((ratings < 1) | (ratings > 5))))
print("every movie has a title:", all(t is not None for t in titles))

print(f"ratings: {len(ratings):,}   users: {n_users}   movies: {n_items}")
print("rating values:", np.unique(ratings), "  mean rating:", round(ratings.mean(), 3))

# ### Building R


R = np.full((n_users, n_items), np.nan)
R[user_idx, item_idx] = ratings

density = np.sum(~np.isnan(R)) / R.size
print(f"R shape: {R.shape}   observed entries: {density:.2%}   missing: {1 - density:.2%}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(ratings, bins=np.arange(0.5, 6), rwidth=0.8)
ax[0].set(title="Distribution of ratings", xlabel="rating", ylabel="count")
ax[1].hist(np.sum(~np.isnan(R), axis=0), bins=50)
ax[1].set(title="Ratings per movie", xlabel="number of ratings", ylabel="number of movies")
plt.tight_layout(); plt.show()

# ## 2. Train / test split
# 
# We hold out a random 20% of the **observed** ratings. Those entries are hidden (set to `NaN`) in the training matrix and are only used at the end to measure prediction error.


n_ratings = len(ratings)
perm = rng.permutation(n_ratings)
n_test = int(TEST_FRACTION * n_ratings)
test, train = perm[:n_test], perm[n_test:]

u_tr, i_tr, r_tr = user_idx[train], item_idx[train], ratings[train]
u_te, i_te, r_te = user_idx[test],  item_idx[test],  ratings[test]

R_train = np.full((n_users, n_items), np.nan)
R_train[u_tr, i_tr] = r_tr

print(f"train ratings: {len(r_tr):,}   test ratings: {len(r_te):,}")
print("movies with no training rating:", int(np.sum(np.all(np.isnan(R_train), axis=0))))

# ## 3. Imputation with item means (by hand)
# 
# The SVD needs a complete matrix. For each movie $i$, with $\Omega_i$ the set of users who rated it in the training set,
# 
# $$
# \bar r_i = \frac{1}{|\Omega_i|}\sum_{a\in\Omega_i} R_{ai},
# \qquad
# \tilde R_{ai} =
# \begin{cases}
# R_{ai} & \text{if observed},\\
# \bar r_i & \text{if missing.}
# \end{cases}
# $$
# 
# A movie with no training ratings gets the global mean $\mu$ instead. All means use **training data only**, so no information leaks from the test set.


def item_means(R):
    # Mean rating of each column, ignoring NaN. Columns with no ratings get the global mean.
    observed = ~np.isnan(R)
    counts = observed.sum(axis=0)
    sums = np.where(observed, R, 0.0).sum(axis=0)
    global_mean = sums.sum() / counts.sum()
    means = np.full(R.shape[1], global_mean)
    has_ratings = counts > 0
    means[has_ratings] = sums[has_ratings] / counts[has_ratings]
    return means, global_mean

def impute(R, fill_values):
    # Replace NaN in column i by fill_values[i]
    return np.where(np.isnan(R), fill_values[np.newaxis, :], R)

mu_item, mu = item_means(R_train)
R_filled = impute(R_train, mu_item)

print(f"global training mean mu = {mu:.3f}")
print("any NaN left?", np.isnan(R_filled).any())
print("observed entries unchanged?", np.allclose(R_filled[u_tr, i_tr], r_tr))

# ## 4. Truncated SVD and rank-$k$ reconstruction
# 
# We compute the (thin) SVD **once**: $\tilde R = U\Sigma V^\top$ with $U\in\mathbb R^{943\times 943}$, $\Sigma=\mathrm{diag}(\sigma_1\ge\sigma_2\ge\dots)$ and $V^\top\in\mathbb R^{943\times 1682}$. For any *k*, the truncation just keeps the first *k* columns of *U*, the first *k* singular values and the first *k* rows of $V^\top$.


U, s, Vt = np.linalg.svd(R_filled, full_matrices=False)
print("U:", U.shape, "  s:", s.shape, "  Vt:", Vt.shape)
print("first 10 singular values:", s[:10].round(1))

# Sanity check: the full SVD reproduces the matrix
print("max |U S V^T - R_filled| =", np.abs((U * s) @ Vt - R_filled).max())

# Orthogonality: U^T U = I and V^T V = I
I = np.eye(len(s))
print("max |U^T U - I| =", np.abs(U.T @ U - I).max())
print("max |V^T V - I| =", np.abs(Vt @ Vt.T - I).max())
print("singular values non-negative and sorted:", bool(np.all(s >= 0) and np.all(np.diff(s) <= 0)))

energy = np.cumsum(s**2) / np.sum(s**2)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].semilogy(s, ".")
ax[0].set(title="Singular values (log scale)", xlabel="j", ylabel=r"$\sigma_j$")
ax[1].plot(np.arange(1, len(s) + 1), energy)
ax[1].set(title=r"Cumulative energy $\sum_{j\leq k}\sigma_j^2 / \sum_j \sigma_j^2$", xlabel="k")
plt.tight_layout(); plt.show()

# The rank-*k* reconstruction, written by hand: scale the first $k$ columns of *U* by the singular values, then multiply by the first *k* rows of $V^\top$. Predictions are clipped to the valid rating range [1,5].
# 
# For the test set we only need the entries *(a,i)* that were held out, so we evaluate $\hat r_{ai}=\sum_{j\le k}U_{aj}\sigma_jV^\top_{ji}$ directly at those positions instead of building the whole matrix.


def rank_k_reconstruction(U, s, Vt, k):
    # R_k = U_k diag(s_k) V_k^T
    return (U[:, :k] * s[:k]) @ Vt[:k, :]

def predict(U, s, Vt, k, users, items):
    # Rank-k predicted ratings for the given (user, item) pairs, clipped to [1, 5]
    pred = np.sum(U[users, :k] * s[:k] * Vt[:k, items].T, axis=1)
    return np.clip(pred, 1, 5)

def rmse(y_true, y_pred):
    # Root mean squared error
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

# Eckart-Young check: the Frobenius error of the rank-k approximation
# must equal sqrt(sigma_{k+1}^2 + ... + sigma_r^2)
for k in [1, 10, 50]:
    err = np.linalg.norm(R_filled - rank_k_reconstruction(U, s, Vt, k), "fro")
    theory = np.sqrt(np.sum(s[k:] ** 2))
    print(f"k = {k:>2}:  ||R - R_k||_F = {err:.6f}   sqrt(sum of discarded sigma^2) = {theory:.6f}")

# Check that the shortcut gives the same numbers as the full reconstruction
k_check = 10
full = np.clip(rank_k_reconstruction(U, s, Vt, k_check), 1, 5)
print("same predictions?", np.allclose(full[u_te, i_te], predict(U, s, Vt, k_check, u_te, i_te)))

# ## 5. RMSE vs *k*, compared with baselines
# 
# $$
# \mathrm{RMSE} = \sqrt{\frac{1}{|T|}\sum_{(a,i)\in T}\left(r_{ai}-\hat r_{ai}\right)^2},
# $$
# 
# where $T$ is the test set. Baselines:
# 
# - **Global mean:** predict $\hat r_{ai}=\mu$ for everyone (the "mean rating" baseline).
# - **Item mean:** predict $\hat r_{ai}=\bar r_i$ - exactly what the imputation uses, so it shows what the SVD adds on top of the filled matrix.


rmse_global = rmse(r_te, np.full_like(r_te, mu))
rmse_item = rmse(r_te, mu_item[i_te])

ks = [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 943]
test_rmse  = np.array([rmse(r_te, predict(U, s, Vt, k, u_te, i_te)) for k in ks])
train_rmse = np.array([rmse(r_tr, predict(U, s, Vt, k, u_tr, i_tr)) for k in ks])

best = int(np.argmin(test_rmse))
k_best = ks[best]

print(f"Baseline - global mean : RMSE = {rmse_global:.4f}")
print(f"Baseline - item mean   : RMSE = {rmse_item:.4f}\n")
print(f"{'k':>5} {'train RMSE':>11} {'test RMSE':>10}")
for k, a, b in zip(ks, train_rmse, test_rmse):
    print(f"{k:>5} {a:>11.4f} {b:>10.4f}" + ("   <- best" if k == k_best else ""))

print(f"\nBest k = {k_best}: test RMSE {test_rmse[best]:.4f}, "
      f"{100 * (1 - test_rmse[best] / rmse_global):.1f}% below the global-mean baseline, "
      f"{100 * (1 - test_rmse[best] / rmse_item):.1f}% below the item-mean baseline")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(ks, test_rmse, "o-", label="truncated SVD - test")
ax.plot(ks, train_rmse, "s--", alpha=0.6, label="truncated SVD - train")
ax.axhline(rmse_global, color="red", ls=":", label=f"global mean baseline ({rmse_global:.3f})")
ax.axhline(rmse_item, color="gray", ls="-.", label=f"item mean baseline ({rmse_item:.3f})")
ax.axvline(k_best, color="green", alpha=0.3, label=f"best k = {k_best}")
ax.set_xscale("log")
ax.set(xlabel="k (number of latent factors, log scale)", ylabel="RMSE",
       title="Prediction error vs rank of the approximation")
ax.legend(); plt.tight_layout(); plt.show()

# **Results (seed 42).** The global-mean baseline gives RMSE $\approx$ 1.124 and the item-mean baseline $\approx$ 1.019. The truncated SVD reaches its lowest test RMSE, $\approx$ 0.973, at $k\approx$ 10-12. That is about 13.5% below the global mean and 4.6% below the item mean. The curve is very flat between k=8 and k=15, so any value in that range is a reasonable choice.
# 
# **How to read the plot.**
# 
# - Even **k=1** already beats the item-mean baseline (RMSE $\approx$ 1.001). The rank-1 prediction is $\hat r_{ai}=\sigma_1 U_{a1}V_{i1}$. Because $V_{i1}$ is almost proportional to the item mean (Section 7), this amounts to scaling the item means up or down per user. It captures the fact that some users rate more generously than others.
# - The **training RMSE** keeps falling as $k$ grows: with more factors $R_k$ copies the training matrix more closely, and at full rank it reproduces it exactly.
# - The **test RMSE** falls at first, because the first factors capture real, shared taste patterns. After a point it rises again: the extra factors fit noise and the arbitrary item-mean values we filled in (overfitting). This is the bias–variance trade-off, with $k$ as the complexity parameter.
# - At full rank $R_k=\tilde R$, so every held-out entry is predicted by its imputed value, and the test RMSE goes back to the **item-mean baseline**.
# - Both SVD and item means beat the **global mean** clearly, because movies differ a lot in average quality.
# 
# *Caveat:* $k$ is chosen here by looking at the test RMSE, which makes the best test score slightly optimistic. A stricter set-up would pick $k$ on a separate validation split taken from the training data.


# ## 6. Recommendations for one user
# 
# We use the model with the best *k*. For the chosen user we take the predicted ratings for all movies they have **not** rated (in train or test), and list the highest ones. We only recommend movies with at least 20 training ratings: a movie rated 5 by a single person has an item mean of 5, and would otherwise top every list. Their own top-rated movies are shown first, for context.


USER_ID = 1                     # MovieLens user id (1-based)
a = USER_ID - 1
N_REC = 10
MIN_RATINGS_REC = 20            # only recommend movies with enough ratings to trust their mean

R_best = np.clip(rank_k_reconstruction(U, s, Vt, k_best), 1, 5)
already_rated = ~np.isnan(R[a])          # rated in train OR test

print(f"User {USER_ID} rated {already_rated.sum()} movies. Favourites (rating 5):")
fav = np.where(R[a] == 5)[0]
for i in fav[np.argsort(-np.sum(~np.isnan(R[:, fav]), axis=0))][:10]:
    print(f"   {titles[i]:<45} [{genre_str(i)}]")

n_ratings_per_movie = np.sum(~np.isnan(R_train), axis=0)
candidate = ~already_rated & (n_ratings_per_movie >= MIN_RATINGS_REC)
scores = np.where(candidate, R_best[a], -np.inf)
top = np.argsort(-scores)[:N_REC]

print(f"\nTop {N_REC} recommendations for user {USER_ID} (k = {k_best}):")
print(f"{'pred':>5}  {'#ratings':>8}  title")
for i in top:
    print(f"{R_best[a, i]:>5.2f}  {n_ratings_per_movie[i]:>8}  {titles[i]}  [{genre_str(i)}]")

# **Comment.** User 1's five-star movies are mostly big crowd-pleasers: *Star Wars* and its sequels, *Raiders of the Lost Ark*, *Back to the Future*, *Toy Story*. The model instead recommends acclaimed classics they haven't seen: *Casablanca*, *Rear Window*, *Vertigo*, *North by Northwest*, *Chinatown*, *L.A. Confidential*. There are two reasons:
# 
# 1. User 1 has rated 272 movies, including nearly every blockbuster, so most of the movies left to recommend are older or less mainstream titles.
# 2. With *k=12* the prediction is still dominated by factor 1, which is essentially the item mean (Section 7). The highest-rated unseen movies therefore tend to be the ones everybody rates highly. The taste factors then shift the ranking: user 1 sits slightly on the "mainstream" side of factor 2 and favours plot-driven thrillers and mysteries over, for example, documentaries.
# 
# The recommendations combine the movie's average quality (item mean) with how well the movie's factor profile matches the user's profile. Without the minimum-ratings filter the list fills up with obscure movies rated 5 by one or two people, because the imputation gives them an item mean of 5.


# ## 7. Interpreting the first latent factors
# 
# Column *j* of *V* (row *j* of $V^\top$) gives the **loading** of every movie on factor *j*. Movies at the two extremes of a factor are the ones that define it. The sign of a singular vector is arbitrary (flipping both $\mathbf u_j$ and $\mathbf v_j$ gives the same $R_k$), so only the contrast between the two ends matters.
# 
# To keep the lists readable we only show movies with at least 50 training ratings. We also average the loadings per genre.


MIN_RATINGS = 50
N_SHOW = 8
popular = np.where(n_ratings_per_movie >= MIN_RATINGS)[0]
print(f"{len(popular)} movies with >= {MIN_RATINGS} training ratings\n")

for j in range(3):
    v = Vt[j]
    order = popular[np.argsort(v[popular])]
    print(f"=== Factor {j + 1}   (sigma = {s[j]:.1f}) ===")
    print("  Highest loadings:")
    for i in order[::-1][:N_SHOW]:
        print(f"    {v[i]:+.4f}  {titles[i]:<42} [{genre_str(i)}]")
    print("  Lowest loadings:")
    for i in order[:N_SHOW]:
        print(f"    {v[i]:+.4f}  {titles[i]:<42} [{genre_str(i)}]")
    print()

# Average loading per genre (popular movies only), for the first three factors
genre_loading = np.array([
    [Vt[j, popular][genre_flags[popular, g] == 1].mean() if genre_flags[popular, g].sum() >= 5 else np.nan
     for g in range(len(GENRES))]
    for j in range(3)
])

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for j, ax in enumerate(axes):
    ax.barh(GENRES, genre_loading[j])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"Factor {j + 1}: mean loading by genre")
axes[0].invert_yaxis()
plt.tight_layout(); plt.show()

# How the first factor relates to the item means
corr = np.corrcoef(Vt[0, popular], mu_item[popular])[0, 1]
print(f"Correlation between factor-1 loadings and item mean rating: {corr:.3f}")

# **Interpretation.**
# 
# **Factor 1: overall quality (the item mean).** $\sigma_1\approx$ 4022 is about 85 times larger than $\sigma_2\approx$ 47, so this factor dominates $\tilde R$. All loadings have the same sign, and they correlate almost perfectly ($r\approx$ 1.00) with the item mean. Why: the imputed matrix is about 94% item means, so most columns are close to constant, and the best rank-1 fit is essentially "every user x each movie's average". The top movies are the critically acclaimed ones (*Shawshank Redemption*, *Schindler's List*, *Casablanca*, the Wallace & Gromit shorts). The bottom ones are poorly reviewed 1996-97 comedies and sequels (*McHale's Navy*, *Striptease*, *Batman & Robin*). So factor 1 measures how good a movie is on average, not what kind of movie it is. This is also why it is not centred at zero.
# 
# **Factor 2: mainstream blockbusters vs. niche/arthouse.** At the negative end are big action, adventure and sci-fi hits (*Independence Day*, *Return of the Jedi*, the Indiana Jones films, *Mission: Impossible*, *The Rock*). At the positive end are independent, foreign and documentary films (*Crumb*, *Hoop Dreams*, *My Life as a Dog*, *Trainspotting*, *Rosencrantz and Guildenstern Are Dead*). In the genre bars, Action, Sci-Fi and Adventure are the most negative, and Drama and Film-Noir sit near zero or above. The loadings also correlate with popularity ($r\approx$ -0.58 with the log number of ratings).
# 
# **Factor 3: established crowd-pleasers vs. recent romances (a weaker pattern).** The positive end mixes action and adventure hits with older well-known favourites (*True Lies*, *Top Gun*, *Blade Runner*, *Butch Cassidy and the Sundance Kid*, *The Sting*, *M\*A\*S\*H*). Western, Adventure and Sci-Fi have the highest mean loadings. The negative end is mostly recent (1994–97) romances and gentle comedies (*Forget Paris*, *French Kiss*, *Il Postino*, *Mrs. Brown*, *Chasing Amy*). The genre averages are small here, though, so this factor is less clean than factor 2. As **j** grows, factors capture weaker and noisier patterns.


# ## 8. Validation against library routines
# 
# The main pipeline above uses only NumPy. As rule R2 allows, we use library routines **afterwards** to check the results:
# 
# - `scipy.sparse.linalg.svds` computes the top singular values independently. They should match ours.
# - scikit-learn's `TruncatedSVD` builds its own rank-*k* approximation. Its test RMSE should match our hand-coded value.
# - `sklearn.metrics.mean_squared_error` checks the hand-coded RMSE function.
# 
# If SciPy or scikit-learn is not installed, the cell skips these checks instead of crashing.


try:
    from scipy.sparse.linalg import svds
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics import mean_squared_error

    # 1) Top singular values from SciPy
    s_lib = np.sort(svds(R_filled, k=20)[1])[::-1]
    print("max |sigma_ours - sigma_scipy| (top 20):", np.abs(s[:20] - s_lib).max())

    # 2) Rank-k reconstruction with scikit-learn
    tsvd = TruncatedSVD(n_components=k_best, algorithm="arpack", random_state=SEED)
    R_lib = tsvd.inverse_transform(tsvd.fit_transform(R_filled))
    pred_lib = np.clip(R_lib[u_te, i_te], 1, 5)
    print(f"test RMSE, k = {k_best}:  ours = {test_rmse[best]:.6f}   scikit-learn = {rmse(r_te, pred_lib):.6f}")

    # 3) RMSE function
    pred = predict(U, s, Vt, k_best, u_te, i_te)
    print(f"RMSE:  ours = {rmse(r_te, pred):.10f}   sklearn = {np.sqrt(mean_squared_error(r_te, pred)):.10f}")
except ImportError as e:
    print("Library check skipped:", e)

# ## 9. Conclusions
# 
# - A rank-12 approximation of the item-mean-filled rating matrix predicts the held-out ratings with RMSE $\approx$ 0.973. The global-mean baseline gives 1.124 and the item-mean baseline gives 1.019.
# - Too many factors overfit: training RMSE falls to 0 at full rank while test RMSE climbs back to the item-mean baseline. A small number of factors (about 10) captures most of the useful structure.
# - The factors can be interpreted: factor 1 is overall quality (the item mean), factor 2 contrasts mainstream blockbusters with arthouse/niche films, and factor 3 is a weaker contrast between established crowd-pleasers and recent romances.
# 
# **Limitations and extensions.** Filling missing entries with item means treats about 94% of the matrix as if it were real data, which biases the factors. Koren, Bell & Volinsky (2009) instead fit **U** and **V** only on the *observed* ratings, with user and item bias terms and regularisation (e.g. by stochastic gradient descent or alternating least squares), which gives clearly lower RMSE on MovieLens.


# AI Statement: Claude helped summarize the data that we found and also wrote the markdown explanations and LaTeX formulas including the code for the forumlas as well, Claude also helped with checking that the code worked for each step and helped with the SYNTAX so that we could check our work against it and so that the notebook could run smoothly.