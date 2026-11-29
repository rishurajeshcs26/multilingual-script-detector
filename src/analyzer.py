# Contributor: Rishu Rajesh / rishurajeshcs26 (building on Q3-Q6 math by Zayana N / zayana)
# Character N-Gram Language Identification & Malayalam Script Profiler (Q3-Q9)

from collections import Counter
import numpy as np
import pandas as pd


class CharacterNgramIdentifier:
    """
    Encapsulated character n-gram language identifier and script profiler.

    Supports configurable n-gram length (default n=3 for trigrams; set
    ngram_size=2 for bigrams) and implements:
      - Q3: Profile construction and validation (ValueError if top_n < 10)
      - Q4: Vectorized cosine similarity via np.dot(), np.linalg.norm(), np.allclose()
      - Q5: High-confidence boolean masking (> 0.85) & Dravidian set overlap
      - Q6: OLS regression (Confidence_Score ~ Char_Length) via np.linalg.lstsq()
      - Q7-Q9: Pandas language audit, Script Family pivot_table, and pd.melt()
    """

    def __init__(self, file_path="data/processed/clean_language_detection.csv", ngram_size=3):
        if ngram_size < 1:
            raise ValueError("ngram_size must be at least 1")

        self.file_path = file_path
        self.ngram_size = ngram_size

        # Core dataset and profile state
        self.data = None
        self.language_counters = {}
        self.language_profiles = {}
        self.languages = []
        self.vocabulary = []
        self.ngram_index = {}

        # Vectorized similarity and prediction state (Q4-Q5)
        self.text_vectors = None
        self.language_centroids = None
        self.cosine_similarity = None
        self.normalized_similarity = None
        self.predicted_languages = None
        self.confidence_scores = None

    def extract_ngrams(self, text):
        """
        Extract sliding-window character n-grams of length `self.ngram_size`
        from `text` (lowercased) and return a Counter of frequencies.
        """
        cleaned = str(text).lower()
        n = self.ngram_size
        if len(cleaned) < n:
            return Counter()
        return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))

    def load_from_csv(self):
        """Load the cleaned dataset CSV and compute character lengths."""
        df = pd.read_csv(self.file_path)
        required = {"Text", "Language"}
        if not required.issubset(df.columns):
            raise KeyError(f"Missing required columns: {required - set(df.columns)}")

        df = df.dropna(subset=["Text", "Language"]).copy()
        df["Text"] = df["Text"].astype(str)
        df["Language"] = df["Language"].astype(str)
        df["Char_Length"] = df["Text"].str.len()

        self.data = df.reset_index(drop=True)
        return self.data

    def build_language_profiles(self, top_n=300):
        """
        Build per-language n-gram frequency profiles keeping the top `top_n`
        most frequent n-grams per language. Raises ValueError if top_n < 10.
        """
        if top_n < 10:
            raise ValueError("top_n must be at least 10")
        if self.data is None:
            raise ValueError("Please load the dataset first via load_from_csv()")

        self.language_counters = {}
        self.language_profiles = {}

        # Precompute per-text n-gram counters once for reuse in Q4
        self._text_counters = [self.extract_ngrams(t) for t in self.data["Text"]]

        self.languages = sorted(self.data["Language"].unique())
        for language in self.languages:
            self.language_counters[language] = Counter()

        for counter, language in zip(self._text_counters, self.data["Language"]):
            self.language_counters[language].update(counter)

        vocab_set = set()
        for language in self.languages:
            top_items = self.language_counters[language].most_common(top_n)
            self.language_profiles[language] = dict(top_items)
            vocab_set.update(ngram for ngram, _ in top_items)

        self.vocabulary = sorted(vocab_set)
        self.ngram_index = {ngram: idx for idx, ngram in enumerate(self.vocabulary)}
        return self.language_profiles

    def summary_report(self):
        """Print and return a structured summary of loaded data and profiles (Q3)."""
        if self.data is None:
            raise ValueError("Please load the dataset first")
        if not self.language_profiles:
            raise ValueError("Please build language profiles first")

        profile_sizes = {lang: len(prof) for lang, prof in self.language_profiles.items()}
        summary = {
            "total_samples": int(len(self.data)),
            "num_languages": int(self.data["Language"].nunique()),
            "ngram_size": int(self.ngram_size),
            "vocabulary_size": int(len(self.vocabulary)),
            "profile_sizes": profile_sizes,
        }

        print(f"\n===== CHARACTER {self.ngram_size}-GRAM SUMMARY =====")
        print(f"Total samples: {summary['total_samples']}")
        print(f"Number of languages: {summary['num_languages']}")
        print(f"Combined vocabulary size: {summary['vocabulary_size']}")
        for lang, size in profile_sizes.items():
            print(f"  {lang:<12} -> {size} unique top {self.ngram_size}-grams")
        return summary

    def compute_cosine_similarity(self):
        """
        Q4: Vectorize texts and language centroids into NumPy arrays, compute
        cosine similarity using two equivalent vectorized formulations, and
        verify equivalence with np.allclose().
        """
        if not self.language_profiles:
            raise ValueError("Build language profiles before computing similarity")

        num_texts = len(self._text_counters)
        num_vocab = len(self.vocabulary)
        num_langs = len(self.languages)

        text_vectors = np.zeros((num_texts, num_vocab), dtype=np.float32)
        for row, counter in enumerate(self._text_counters):
            for ngram, count in counter.items():
                col = self.ngram_index.get(ngram)
                if col is not None:
                    text_vectors[row, col] = count

        language_centroids = np.zeros((num_langs, num_vocab), dtype=np.float32)
        for row, language in enumerate(self.languages):
            for ngram, count in self.language_counters[language].items():
                col = self.ngram_index.get(ngram)
                if col is not None:
                    language_centroids[row, col] = count

        text_norms = np.linalg.norm(text_vectors, axis=1, keepdims=True)
        centroid_norms = np.linalg.norm(language_centroids, axis=1, keepdims=True)

        # Formulation 1: raw dot product divided by norm outer product
        dot_products = np.dot(text_vectors, language_centroids.T)
        denominator = text_norms * centroid_norms.T
        cosine_similarity = np.divide(
            dot_products,
            denominator,
            out=np.zeros_like(dot_products),
            where=denominator != 0,
        )

        # Formulation 2: dot product of L2-normalized vectors
        norm_texts = np.divide(
            text_vectors, text_norms, out=np.zeros_like(text_vectors), where=text_norms != 0
        )
        norm_centroids = np.divide(
            language_centroids,
            centroid_norms,
            out=np.zeros_like(language_centroids),
            where=centroid_norms != 0,
        )
        normalized_similarity = np.dot(norm_texts, norm_centroids.T)

        allclose_verified = bool(
            np.allclose(cosine_similarity, normalized_similarity, atol=1e-5)
        )

        predicted_indices = np.argmax(normalized_similarity, axis=1)
        predicted_languages = np.array(self.languages)[predicted_indices]
        confidence_scores = np.max(normalized_similarity, axis=1)

        self.text_vectors = text_vectors
        self.language_centroids = language_centroids
        self.cosine_similarity = cosine_similarity
        self.normalized_similarity = normalized_similarity
        self.predicted_languages = predicted_languages
        self.confidence_scores = confidence_scores

        self.data["Predicted_Language"] = predicted_languages
        self.data["Confidence_Score"] = confidence_scores.astype(float)

        accuracy = float((predicted_languages == self.data["Language"].to_numpy()).mean())

        return {
            "allclose_verified": allclose_verified,
            "text_vectors_shape": text_vectors.shape,
            "centroids_shape": language_centroids.shape,
            "similarity_shape": normalized_similarity.shape,
            "text_vectors_bytes": int(text_vectors.nbytes),
            "accuracy": accuracy,
        }

    def analyze_confidence_and_dravidian_overlap(self, threshold=0.85):
        """
        Q5: Apply NumPy boolean masking (> threshold), compute confidence mean/std,
        filter Dravidian languages (Malayalam, Tamil, Kannada) with & and |,
        and analyze shared n-grams using Python sets.
        """
        if self.confidence_scores is None:
            raise ValueError("Run compute_cosine_similarity() first")

        high_conf_mask = self.confidence_scores > threshold
        high_conf_count = int(np.sum(high_conf_mask))
        total_samples = int(len(self.data))
        high_conf_pct = (high_conf_count / total_samples) * 100.0 if total_samples else 0.0

        dravidian_mask = (
            (self.predicted_languages == "Malayalam")
            | (self.predicted_languages == "Tamil")
            | (self.predicted_languages == "Kannada")
        )
        dravidian_high_conf_mask = dravidian_mask & high_conf_mask
        dravidian_counts = (
            pd.Series(self.predicted_languages[dravidian_high_conf_mask])
            .value_counts()
            .to_dict()
        )

        ml_set = set(self.language_counters.get("Malayalam", {}).keys())
        ta_set = set(self.language_counters.get("Tamil", {}).keys())
        kn_set = set(self.language_counters.get("Kannada", {}).keys())

        common_all_three = ml_set & ta_set & kn_set
        ml_ta = ml_set & ta_set
        ml_kn = ml_set & kn_set
        ta_kn = ta_set & kn_set

        return {
            "threshold": threshold,
            "total_samples": total_samples,
            "high_confidence_count": high_conf_count,
            "high_confidence_pct": float(high_conf_pct),
            "mean_confidence": float(np.mean(self.confidence_scores)),
            "std_confidence": float(np.std(self.confidence_scores)),
            "dravidian_high_conf_total": int(np.sum(dravidian_high_conf_mask)),
            "dravidian_high_conf_counts": {k: int(v) for k, v in dravidian_counts.items()},
            "shared_ml_ta": len(ml_ta),
            "shared_ml_kn": len(ml_kn),
            "shared_ta_kn": len(ta_kn),
            "shared_all_three": len(common_all_three),
            "sample_common_ngrams": sorted(common_all_three)[:20],
        }

    def fit_confidence_ols(self, target_confidence=0.95):
        """
        Q6: Fit Ordinary Least Squares regression:
            Confidence_Score = b0 + b1 * Char_Length
        using np.column_stack(), np.linalg.lstsq(), and @.
        """
        if self.confidence_scores is None:
            raise ValueError("Run compute_cosine_similarity() first")

        x = self.data["Char_Length"].to_numpy(dtype=float)
        y = self.confidence_scores.astype(float)
        x_design = np.column_stack((np.ones(len(x)), x))

        beta, _, _, _ = np.linalg.lstsq(x_design, y, rcond=None)
        intercept = float(beta[0])
        slope = float(beta[1])
        y_pred = x_design @ beta

        rss = float(np.sum((y - y_pred) ** 2))
        tss = float(np.sum((y - np.mean(y)) ** 2))
        r_squared = float(1.0 - (rss / tss)) if tss != 0 else float("nan")

        minimum_length = None
        estimated_confidence = None
        extrapolated = False

        if slope > 0:
            required_length = (target_confidence - intercept) / slope
            minimum_length = max(0, int(np.floor(required_length)) + 1)
            estimated_confidence = float(intercept + slope * minimum_length)
            extrapolated = bool(minimum_length > float(np.max(x)))

        return {
            "intercept": intercept,
            "slope": slope,
            "r_squared": r_squared,
            "rss": rss,
            "tss": tss,
            "target_confidence": target_confidence,
            "minimum_length": minimum_length,
            "estimated_confidence": estimated_confidence,
            "extrapolated": extrapolated,
        }

    def audit_language_stats(self):
        """
        Q7: Perform Pandas sample-count and character-length audit across
        all 17 languages using .groupby('Language').agg() and .describe().
        """
        if self.data is None:
            raise ValueError("Load dataset first")

        grouped = (
            self.data.groupby("Language")
            .agg(
                Sample_Count=("Text", "count"),
                Mean_Char_Length=("Char_Length", "mean"),
                Median_Char_Length=("Char_Length", "median"),
                Min_Char_Length=("Char_Length", "min"),
                Max_Char_Length=("Char_Length", "max"),
                Std_Char_Length=("Char_Length", "std"),
            )
            .sort_values("Sample_Count", ascending=False)
        )
        overall_describe = self.data[["Char_Length"]].describe()
        return {"by_language": grouped, "describe": overall_describe}

    def assign_script_family(self):
        """
        Assign each row a Script_Family using np.select() across Dravidian,
        Devanagari, Latin, Cyrillic, and Arabic (with Greek mapped to Other).
        """
        if self.data is None:
            raise ValueError("Load dataset first")

        lang = self.data["Language"]
        conditions = [
            lang.isin(["Malayalam", "Tamil", "Kannada"]),
            lang.isin(["Hindi"]),
            lang.isin(["Arabic"]),
            lang.isin(["Russian"]),
            lang.isin([
                "English", "French", "Spanish", "Portugeese", "Italian",
                "Sweedish", "Dutch", "Turkish", "German", "Danish",
            ]),
        ]
        choices = ["Dravidian", "Devanagari", "Arabic", "Cyrillic", "Latin"]
        self.data["Script_Family"] = np.select(conditions, choices, default="Other")
        return self.data["Script_Family"]

    def build_script_pivot_table(self):
        """
        Q8: Build a Script Family pivot_table(margins=True) summarizing mean
        character length and confidence score across the 5 primary script families.
        """
        if self.confidence_scores is None:
            raise ValueError("Run compute_cosine_similarity() first")

        if "Script_Family" not in self.data.columns:
            self.assign_script_family()

        primary_families = ["Dravidian", "Devanagari", "Latin", "Cyrillic", "Arabic"]
        subset = self.data[self.data["Script_Family"].isin(primary_families)]
        pivot = pd.pivot_table(
            subset,
            index="Script_Family",
            values=["Char_Length", "Confidence_Score"],
            aggfunc="mean",
            margins=True,
            margins_name="All",
        )
        return pivot

    def find_discriminative_trigrams(self, lang_a="Malayalam", lang_b="Tamil", top_k=5):
        """
        Q9: Use wide-to-long pd.melt() and .nlargest(top_k) to identify the most
        discriminative n-grams separating `lang_a` (Malayalam) and `lang_b` (Tamil).
        """
        if not self.language_counters:
            raise ValueError("Build language profiles first")

        counter_a = self.language_counters.get(lang_a, Counter())
        counter_b = self.language_counters.get(lang_b, Counter())
        total_a = sum(counter_a.values()) or 1
        total_b = sum(counter_b.values()) or 1

        candidate_ngrams = sorted(
            set(k for k, _ in counter_a.most_common(150))
            | set(k for k, _ in counter_b.most_common(150))
        )

        wide_df = pd.DataFrame({
            "Ngram": candidate_ngrams,
            lang_a: [counter_a[g] / total_a for g in candidate_ngrams],
            lang_b: [counter_b[g] / total_b for g in candidate_ngrams],
        })
        wide_df[f"{lang_a}_Advantage"] = wide_df[lang_a] - wide_df[lang_b]
        wide_df[f"{lang_b}_Advantage"] = wide_df[lang_b] - wide_df[lang_a]

        long_df = pd.melt(
            wide_df,
            id_vars=["Ngram"],
            value_vars=[lang_a, lang_b],
            var_name="Language",
            value_name="Relative_Frequency",
        )

        top_a = wide_df.nlargest(top_k, f"{lang_a}_Advantage")[
            ["Ngram", lang_a, lang_b, f"{lang_a}_Advantage"]
        ]
        top_b = wide_df.nlargest(top_k, f"{lang_b}_Advantage")[
            ["Ngram", lang_b, lang_a, f"{lang_b}_Advantage"]
        ]

        return {
            "melted": long_df,
            f"top_{lang_a}": top_a,
            f"top_{lang_b}": top_b,
        }

    def run_full_analysis(self, top_n=300):
        """Execute Q3-Q9 end-to-end and return all computed metrics and tables."""
        self.load_from_csv()
        self.build_language_profiles(top_n=top_n)
        summary = self.summary_report()
        cosine_stats = self.compute_cosine_similarity()
        confidence_stats = self.analyze_confidence_and_dravidian_overlap()
        ols_stats = self.fit_confidence_ols()
        audit_stats = self.audit_language_stats()
        self.assign_script_family()
        script_pivot = self.build_script_pivot_table()
        discriminative = self.find_discriminative_trigrams()

        return {
            "summary": summary,
            "cosine": cosine_stats,
            "confidence": confidence_stats,
            "ols": ols_stats,
            "audit": audit_stats,
            "script_pivot": script_pivot,
            "discriminative": discriminative,
        }
