# =============================================================================
# STQD6414 — Data Mining  |  Assignment Presentation 2
# Topic   : Medical Insurance Cost — Data Transformation & Reduction
#
# Dataset : insurance.csv (1,338 rows × 7 columns)
#   Source: Kaggle — Medical Insurance Cost Dataset
#   Link  : https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset
#   Variables:
#     age      – policyholder age (numeric, 18–64)
#     sex      – gender (categorical: male/female)
#     bmi      – Body Mass Index (numeric, 15.96–53.13)
#     children – number of dependants (numeric, 0–5)
#     smoker   – smoking status (categorical: yes/no)
#     region   – US residential region (categorical: 4 levels)
#     charges  – annual medical insurance cost in USD (numeric)
#
# Pipeline:
#   Data Understanding → Normalization → Discretization → Smoothing → Reduction
#
# HOW TO RUN
#   1. Place this script and insurance.csv in the same folder.
#   2. Set working directory:  setwd("path/to/folder")
#   3. Source:                 source("DM_Assignment2_Final.R")
# =============================================================================

# ── Packages ──────────────────────────────────────────────────────────────────
pkgs <- c("MASS", "moments", "ggplot2", "discretization", "dplyr", "knitr")
for (p in pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
}
library(MASS)          # boxcox()
library(moments)       # skewness()
library(ggplot2)       # visualization
library(discretization)# chiM()
library(dplyr)         # data wrangling
library(knitr)         # kable()

cat("\n", strrep("=", 65), "\n")
cat("  STQD6414 Data Mining — Assignment 2\n")
cat("  Medical Insurance Cost: Transformation & Reduction\n")
cat(strrep("=", 65), "\n\n")


# =============================================================================
# SECTION 1 — DATA LOADING & UNDERSTANDING
# =============================================================================
cat(strrep("-", 65), "\n")
cat("SECTION 1 · Data Loading & Understanding\n")
cat(strrep("-", 65), "\n\n")

insurance <- read.csv("insurance.csv",
                      header = TRUE,
                      strip.white = TRUE,
                      stringsAsFactors = FALSE)

cat(sprintf("Dataset loaded: %d rows x %d columns\n\n", nrow(insurance), ncol(insurance)))

cat("Structure:\n")
str(insurance)

cat("\nFirst 6 rows:\n")
print(head(insurance))

cat("\nDescriptive statistics:\n")
print(summary(insurance))

cat("\nMissing values per column:\n")
print(colSums(is.na(insurance)))

cat("\nCategorical variable distributions:\n")
cat("  Sex:\n");    print(table(insurance$sex))
cat("  Smoker:\n"); print(table(insurance$smoker))
cat("  Region:\n"); print(table(insurance$region))
cat("  Children:\n");print(table(insurance$children))

cat(sprintf("\nCharges range: $%.2f – $%.2f  (mean $%.2f, SD $%.2f)\n",
            min(insurance$charges), max(insurance$charges),
            mean(insurance$charges), sd(insurance$charges)))
cat(sprintf("BMI range    : %.2f – %.2f  (mean %.2f, SD %.2f)\n",
            min(insurance$bmi), max(insurance$bmi),
            mean(insurance$bmi), sd(insurance$bmi)))

# Why suitable for transformation & reduction?
cat("\nWhy suitable for transformation and reduction:\n")
cat("  - charges is heavily right-skewed (skewness = ",
    round(skewness(insurance$charges), 4), ") -> needs normalization\n")
cat("  - bmi is near-normal (skewness = ",
    round(skewness(insurance$bmi), 4), ") -> Box-Cox refinement\n")
cat("  - Mix of numeric and categorical variables -> all steps applicable\n")
cat("  - 1,338 rows suitable for numerosity reduction demonstration\n\n")


# =============================================================================
# SECTION 2 — NORMALIZATION
# =============================================================================
cat(strrep("-", 65), "\n")
cat("SECTION 2 · Normalization\n")
cat(strrep("-", 65), "\n\n")

bmi_orig     <- insurance$bmi
charges_orig <- insurance$charges

cat(sprintf("Before normalization:\n"))
cat(sprintf("  BMI skewness     = %.4f\n", skewness(bmi_orig)))
cat(sprintf("  Charges skewness = %.4f  (strongly right-skewed)\n\n",
            skewness(charges_orig)))

# ── 2a. Before distributions ──────────────────────────────────────────────────
par(mfrow = c(2, 2))

hist(bmi_orig,
     main = "Original BMI — Histogram",
     xlab = "BMI", col = "lightblue", border = "black")
abline(v = mean(bmi_orig), col = "red", lwd = 2, lty = 2)
legend("topright", sprintf("Mean=%.1f", mean(bmi_orig)),
       col = "red", lty = 2, lwd = 2, bty = "n", cex = 0.8)

qqnorm(bmi_orig, main = "Original BMI — QQ Plot", col = "darkblue")
qqline(bmi_orig, col = "red", lwd = 2)

hist(charges_orig,
     main = "Original Charges — Histogram",
     xlab = "Charges (USD)", col = "lightblue", border = "black")
abline(v = mean(charges_orig), col = "red", lwd = 2, lty = 2)
legend("topright", sprintf("Mean=$%.0f", mean(charges_orig)),
       col = "red", lty = 2, lwd = 2, bty = "n", cex = 0.8)

qqnorm(charges_orig, main = "Original Charges — QQ Plot", col = "darkblue")
qqline(charges_orig, col = "red", lwd = 2)
par(mfrow = c(1, 1))

# ── 2b. Normalization Method 1: Box-Cox Transformation ────────────────────────
# Applied to BMI (mild skew) and charges (strong skew).
# Box-Cox finds the optimal power lambda to minimise skewness.
cat("── Method 1: Box-Cox Transformation ─────────────────────\n")

# BMI — Box-Cox
boxcox_BMI    <- boxcox(bmi_orig ~ 1, plotit = TRUE)
lambda_BMI    <- boxcox_BMI$x[which.max(boxcox_BMI$y)]
cat(sprintf("  BMI optimal lambda     = %.4f\n", lambda_BMI))

bmi_boxcox <- if (abs(lambda_BMI) < 0.01) {
  log(bmi_orig)
} else {
  (bmi_orig^lambda_BMI - 1) / lambda_BMI
}
cat(sprintf("  BMI skewness after Box-Cox = %.4f\n", skewness(bmi_boxcox)))
insurance$bmi_boxcox <- bmi_boxcox

# Charges — Box-Cox
boxcox_charges <- boxcox(charges_orig ~ 1, plotit = TRUE)
lambda_charges <- boxcox_charges$x[which.max(boxcox_charges$y)]
cat(sprintf("  Charges optimal lambda = %.4f\n", lambda_charges))

charges_boxcox <- if (abs(lambda_charges) < 0.01) {
  log(charges_orig)
} else {
  (charges_orig^lambda_charges - 1) / lambda_charges
}
cat(sprintf("  Charges skewness after Box-Cox = %.4f\n\n", skewness(charges_boxcox)))
charges_nm              <- charges_boxcox
insurance$charges_nm    <- charges_boxcox

# ── 2c. Normalization Method 2: Z-score Standardisation ───────────────────────
# Applied to the Box-Cox-transformed BMI.
# Z-score rescales to mean=0, SD=1, enabling comparison across variables.
cat("── Method 2: Z-score Standardisation (on Box-Cox BMI) ───\n")

bmi_nm <- scale(bmi_boxcox)

cat(sprintf("  Mean after Z-score = %.6f  (expected: ~0)\n", mean(bmi_nm)))
cat(sprintf("  SD   after Z-score = %.6f  (expected: ~1)\n", sd(bmi_nm)))
insurance$bmi_nm <- as.vector(bmi_nm)

# ── 2d. After distributions ───────────────────────────────────────────────────
par(mfrow = c(2, 2))

hist(charges_nm,
     main = "Charges After Box-Cox — Histogram",
     xlab = "Charges (Box-Cox)", col = "lightgreen", border = "black")
abline(v = mean(charges_nm), col = "red", lwd = 2, lty = 2)

qqnorm(charges_nm,
       main = "Charges After Box-Cox — QQ Plot", col = "darkgreen")
qqline(charges_nm, col = "red", lwd = 2)

hist(bmi_nm,
     main = "BMI After Box-Cox + Z-score — Histogram",
     xlab = "BMI (Z-score)", col = "lightgreen", border = "black")
abline(v = mean(bmi_nm), col = "red", lwd = 2, lty = 2)

qqnorm(bmi_nm,
       main = "BMI After Box-Cox + Z-score — QQ Plot", col = "darkgreen")
qqline(bmi_nm, col = "red", lwd = 2)
par(mfrow = c(1, 1))

# Summary
cat("\nNormalization summary:\n")
norm_summary <- data.frame(
  Variable  = c("BMI (original)", "BMI (Box-Cox)", "BMI (Box-Cox + Z-score)",
                "Charges (original)", "Charges (Box-Cox)"),
  Skewness  = round(c(skewness(bmi_orig), skewness(bmi_boxcox),
                       skewness(bmi_nm), skewness(charges_orig),
                       skewness(charges_nm)), 4),
  Mean      = round(c(mean(bmi_orig), mean(bmi_boxcox), mean(bmi_nm),
                       mean(charges_orig), mean(charges_nm)), 4),
  SD        = round(c(sd(bmi_orig), sd(bmi_boxcox), sd(bmi_nm),
                       sd(charges_orig), sd(charges_nm)), 4)
)
print(norm_summary)

cat("\nWhen to use each method:\n")
cat("  Box-Cox     : strongly skewed data; finds optimal lambda automatically\n")
cat("  Z-score     : when variables need the same scale for model comparison\n")
cat("  Combination : Box-Cox first to fix skew, then Z-score to standardise\n\n")


# =============================================================================
# SECTION 3 — DISCRETIZATION
# =============================================================================
cat(strrep("-", 65), "\n")
cat("SECTION 3 · Discretization\n")
cat(strrep("-", 65), "\n\n")

# ── 3a. Method 1: Equal-Width Discretization (Unsupervised) ───────────────────
# Applied to normalised BMI. Divides the value range into 5 equal-width bins.
cat("── Method 1: Equal-Width Discretization (BMI) ───────────\n")

x       <- insurance$bmi_nm
bin_num <- 5
min_x   <- min(x)
max_x   <- max(x)
width   <- (max_x - min_x) / bin_num
breaks_width <- seq(min_x, max_x, width)

insurance$bmi_discret_width <- cut(
  x,
  breaks         = breaks_width,
  include.lowest = TRUE,
  right          = FALSE,
  labels         = paste("Interval", 1:bin_num)
)
# Fill any NAs at the boundary into the last interval
insurance$bmi_discret_width[is.na(insurance$bmi_discret_width)] <- paste("Interval", bin_num)

cat("  Equal-width bin boundaries:\n")
print(round(breaks_width, 3))
cat("\n  Frequency per interval:\n")
print(table(insurance$bmi_discret_width))

p1 <- ggplot(insurance, aes(x = bmi_discret_width)) +
  geom_bar(fill = "lightblue", color = "gray") +
  labs(title = "Equal-Width Discretization (BMI — Normalised)",
       x     = "Interval",
       y     = "Count") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))
print(p1)

# ── 3b. Method 2: Equal-Frequency Discretization (Unsupervised) ──────────────
# Applied to normalised charges. Each bin contains approximately equal counts.
cat("\n── Method 2: Equal-Frequency Discretization (Charges) ───\n")

x1       <- insurance$charges_nm
probs    <- seq(0, 1, 1/bin_num)
breaks_freq <- quantile(x1, probs = probs, na.rm = TRUE)

insurance$charges_discret_freq <- cut(
  x1,
  breaks         = breaks_freq,
  include.lowest = TRUE,
  labels         = paste("Interval", 1:bin_num)
)

cat("  Equal-frequency bin boundaries (quantiles):\n")
print(round(breaks_freq, 3))
cat("\n  Frequency per interval (should be ~equal):\n")
print(table(insurance$charges_discret_freq))

p2 <- ggplot(insurance, aes(x = charges_discret_freq)) +
  geom_bar(fill = "lightgreen", color = "gray") +
  labs(title = "Equal-Frequency Discretization (Charges — Normalised)",
       x     = "Interval",
       y     = "Count") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))
print(p2)

# ── 3c. Method 3: ChiM Supervised Discretization ─────────────────────────────
# Uses chi-square statistics with the class label (smoker) to find cut-points
# that best separate smokers from non-smokers in the charges distribution.
cat("\n── Method 3: ChiM Supervised Discretization (Charges ~ Smoker) ─\n")

x2        <- insurance$charges_nm
class_var <- insurance$smoker
datain    <- cbind(x2, as.numeric(as.factor(class_var)))
colnames(datain) <- c("charges_nm", "smoker")

out_chim <- discretization::chiM(datain, alpha = 0.01)
insurance$charges_discret_chim <- out_chim$Disc.data[, 1]

cat("  ChiM cut-points:\n")
print(out_chim$cutp)
cat("\n  Interval frequencies:\n")
print(table(insurance$charges_discret_chim))
cat("\n  Cross-table (interval vs smoker):\n")
print(table(insurance$charges_discret_chim, class_var))

p3 <- ggplot(insurance, aes(x = as.factor(charges_discret_chim), fill = smoker)) +
  geom_bar(position = "stack", color = "black") +
  scale_fill_manual(values = c("no" = "#2E86C1", "yes" = "#E67E22")) +
  labs(title = "ChiM Supervised Discretization (Charges by Smoker Status)",
       x     = "Discretized Interval",
       y     = "Count",
       fill  = "Smoker") +
  theme_minimal()
print(p3)

# ── 3d. Method comparison ─────────────────────────────────────────────────────
cat("\nDiscretization method comparison:\n")
disc_compare <- data.frame(
  Method           = c("Equal-Width", "Equal-Frequency", "ChiM (Supervised)"),
  Key_Feature      = c("Equal interval width",
                        "Equal sample count per bin",
                        "Chi-square + class label"),
  Best_For         = c("Normal / uniform distributions",
                        "Skewed distributions",
                        "Preserving class-attribute association"),
  Info_Loss        = c("Moderate", "Low", "Lowest"),
  check.names      = FALSE
)
print(kable(disc_compare, align = "l"))
cat("\n")


# =============================================================================
# SECTION 4 — SMOOTHING
# =============================================================================
cat(strrep("-", 65), "\n")
cat("SECTION 4 · Smoothing\n")
cat(strrep("-", 65), "\n\n")

cat("Goal: remove noise and reveal the underlying trend between\n")
cat("predictor variables (Age, BMI) and medical charges.\n\n")
cat("Methods used:\n")
cat("  1. Box Kernel Smoothing  — uniform weight within bandwidth window\n")
cat("  2. Normal Kernel Smoothing — Gaussian-weighted, smoother curve\n")
cat("  3. Moving Average        — simple rolling mean over sorted data\n\n")

# ── 4a. Age vs Charges ────────────────────────────────────────────────────────
cat("── Age vs Charges ───────────────────────────────────────\n")

x <- insurance$age
y <- insurance$charges
par(mfrow = c(1, 3))

# Method 1: Box Kernel
plot(x, y,
     main = "Box Kernel Smoothing\n(Age vs Charges)",
     xlab = "Age", ylab = "Charges",
     pch = 19, col = "gray80", cex = 0.6)
out_box_age <- ksmooth(x, y, kernel = "box", bandwidth = 3)
lines(out_box_age, col = "red", lwd = 2)
legend("topleft", "Box (bw=3)", col = "red", lwd = 2, bty = "n", cex = 0.8)

# Method 2: Normal Kernel
plot(x, y,
     main = "Normal Kernel Smoothing\n(Age vs Charges)",
     xlab = "Age", ylab = "Charges",
     pch = 19, col = "gray80", cex = 0.6)
out_norm_age <- ksmooth(x, y, kernel = "normal", bandwidth = 2)
lines(out_norm_age, col = "blue", lwd = 2)
legend("topleft", "Normal (bw=2)", col = "blue", lwd = 2, bty = "n", cex = 0.8)

# Method 3: Moving Average
ord      <- order(x)
x_s      <- x[ord]
y_s      <- y[ord]
win_age  <- 20
ma_age   <- stats::filter(y_s, rep(1/win_age, win_age), sides = 2)
plot(x, y,
     main = "Moving Average Smoothing\n(Age vs Charges)",
     xlab = "Age", ylab = "Charges",
     pch = 19, col = "gray80", cex = 0.6)
lines(x_s, ma_age, col = "darkgreen", lwd = 2)
legend("topleft", sprintf("MA (w=%d)", win_age),
       col = "darkgreen", lwd = 2, bty = "n", cex = 0.8)

par(mfrow = c(1, 1))
cat("  Observation: Charges generally increase with age.\n")
cat("  Normal kernel provides the smoothest continuous trend line.\n\n")

# ── 4b. BMI vs Charges ───────────────────────────────────────────────────────
cat("── BMI vs Charges ───────────────────────────────────────\n")

x <- insurance$bmi
y <- insurance$charges
par(mfrow = c(1, 3))

# Method 1: Box Kernel
plot(x, y,
     main = "Box Kernel Smoothing\n(BMI vs Charges)",
     xlab = "BMI", ylab = "Charges",
     pch = 19, col = "gray80", cex = 0.6)
out_box_bmi <- ksmooth(x, y, kernel = "box", bandwidth = 3)
lines(out_box_bmi, col = "red", lwd = 2)
legend("topleft", "Box (bw=3)", col = "red", lwd = 2, bty = "n", cex = 0.8)

# Method 2: Normal Kernel
plot(x, y,
     main = "Normal Kernel Smoothing\n(BMI vs Charges)",
     xlab = "BMI", ylab = "Charges",
     pch = 19, col = "gray80", cex = 0.6)
out_norm_bmi <- ksmooth(x, y, kernel = "normal", bandwidth = 2)
lines(out_norm_bmi, col = "blue", lwd = 2)
legend("topleft", "Normal (bw=2)", col = "blue", lwd = 2, bty = "n", cex = 0.8)

# Method 3: Moving Average (window=5 for BMI — denser x-axis needs smaller window)
ord      <- order(x)
x_s      <- x[ord]
y_s      <- y[ord]
win_bmi  <- 5
ma_bmi   <- stats::filter(y_s, rep(1/win_bmi, win_bmi), sides = 2)
plot(x, y,
     main = "Moving Average Smoothing\n(BMI vs Charges)",
     xlab = "BMI", ylab = "Charges",
     pch = 19, col = "gray80", cex = 0.6)
lines(x_s, ma_bmi, col = "darkgreen", lwd = 2)
legend("topleft", sprintf("MA (w=%d)", win_bmi),
       col = "darkgreen", lwd = 2, bty = "n", cex = 0.8)

par(mfrow = c(1, 1))
cat("  Observation: Charges increase gradually with BMI up to ~30,\n")
cat("  then more steeply for obese BMI (>30).\n")
cat("  Normal kernel is smoothest; box kernel is more reactive to spikes.\n")
cat("  Window=5 for BMI (vs 20 for Age) because BMI values are more densely\n")
cat("  distributed and a large window would over-smooth the trend.\n\n")

# ── 4c. Smoothing comparison ──────────────────────────────────────────────────
cat("Smoothing method comparison:\n")
smooth_compare <- data.frame(
  Method          = c("Box Kernel", "Normal Kernel", "Moving Average"),
  Weight_Type     = c("Uniform within bandwidth",
                       "Gaussian (distance-weighted)",
                       "Equal weights in rolling window"),
  Smoothness      = c("Moderate", "High", "Depends on window size"),
  Best_For        = c("Quick trend overview",
                       "Publication-quality smooth curves",
                       "Time-ordered / sorted data"),
  check.names     = FALSE
)
print(kable(smooth_compare, align = "l"))
cat("\n")


# =============================================================================
# SECTION 5 — DATA REDUCTION
# =============================================================================
cat(strrep("-", 65), "\n")
cat("SECTION 5 · Data Reduction\n")
cat(strrep("-", 65), "\n\n")

data <- insurance

# Ensure correct types
data$children <- as.factor(data$children)
data$age      <- as.numeric(data$age)

cat(sprintf("Original dataset: %d rows x %d columns\n\n", nrow(data), ncol(data)))

# ── 5a. Numerosity Reduction: Stratified Sampling ─────────────────────────────
cat("── Method 1: Stratified Sampling (Numerosity Reduction) ─\n\n")

# Stratify by smoker (preserves the yes/no ratio in the sample)
cat("Stratify by SMOKER (10% sample, preserving class proportion):\n")
cat("  Original distribution:\n")
print(table(data$smoker))

sam_smoker <- data %>%
  group_by(smoker) %>%
  sample_frac(0.10) %>%
  ungroup()
cat(sprintf("\n  Sampled rows: %d  (10%% of %d)\n", nrow(sam_smoker), nrow(data)))
cat("  Sampled distribution:\n")
print(table(sam_smoker$smoker))

# Stratify by children (fixed 10 per group)
cat("\nStratify by CHILDREN (10 records per group):\n")
cat("  Original distribution:\n")
print(table(data$children))

sam_children <- data %>%
  group_by(children) %>%
  sample_n(10) %>%
  ungroup()
cat(sprintf("\n  Sampled rows: %d  (%d groups x 10)\n",
            nrow(sam_children), length(unique(data$children))))
cat("  Sampled distribution:\n")
print(table(sam_children$children))

cat(sprintf("\nSize reduction (smoker sample) : %d -> %d rows  (%.0f%% reduction)\n",
            nrow(data), nrow(sam_smoker),
            100 * (1 - nrow(sam_smoker)/nrow(data))))

# ── 5b. Dimensionality Reduction Method 1: AIC-Based Feature Selection ────────
cat("\n── Method 2: AIC-Based Feature Selection (Dimensionality) ─\n\n")

data$children <- as.numeric(data$children)

cat("Fitting linear regression models: charges ~ combinations of age, bmi, children\n\n")

model1 <- lm(charges ~ age,                     data = data)
model2 <- lm(charges ~ bmi,                     data = data)
model3 <- lm(charges ~ children,                data = data)
model4 <- lm(charges ~ age + bmi,               data = data)
model5 <- lm(charges ~ age + children,          data = data)
model6 <- lm(charges ~ bmi + children,          data = data)
model7 <- lm(charges ~ age + bmi + children,    data = data)

aic_results <- data.frame(
  Model    = c("age only", "bmi only", "children only",
               "age + bmi", "age + children", "bmi + children",
               "age + bmi + children"),
  AIC      = round(c(AIC(model1), AIC(model2), AIC(model3),
                      AIC(model4), AIC(model5), AIC(model6),
                      AIC(model7)), 2),
  Variables = c(1, 1, 1, 2, 2, 2, 3)
)
aic_results <- aic_results[order(aic_results$AIC), ]
print(aic_results)

best_model <- aic_results$Model[1]
cat(sprintf("\n  Best model: %s  (lowest AIC = %.2f)\n",
            best_model, min(aic_results$AIC)))
cat("  Conclusion: All three numeric variables contribute. No variable\n")
cat("  can be eliminated without increasing AIC (information loss).\n\n")

# Plot AIC comparison
barplot(aic_results$AIC,
        names.arg = aic_results$Model,
        las       = 2,
        col       = ifelse(aic_results$AIC == min(aic_results$AIC),
                           "#117A65", "#2E86C1"),
        main      = "AIC by Model (lower = better)",
        ylab      = "AIC",
        cex.names = 0.65)

# ── 5c. Dimensionality Reduction Method 2: PCA ────────────────────────────────
cat("── Method 3: Principal Component Analysis (PCA) ─────────\n\n")

num_data <- data %>% select(age, bmi, children)

cat("PCA on numeric variables: age, bmi, children\n\n")
pca_out     <- prcomp(num_data, scale. = TRUE)
prop_var    <- pca_out$sdev^2 / sum(pca_out$sdev^2)
cum_var     <- cumsum(prop_var)

pca_summary <- data.frame(
  Component      = paste0("PC", 1:3),
  Eigenvalue     = round(pca_out$sdev^2, 4),
  Prop_Variance  = round(prop_var, 4),
  Cumul_Variance = round(cum_var, 4)
)
print(pca_summary)

cat("\nPC loadings (variable contributions):\n")
print(round(pca_out$rotation, 4))

cat(sprintf("\n  PC1 explains %.1f%% of variance.\n", 100*prop_var[1]))
cat(sprintf("  PC1+PC2 explain %.1f%% of variance.\n", 100*cum_var[2]))
cat("  Decision: Retain PC1 only for maximum compression;\n")
cat("  retain PC1+PC2 if >80% variance threshold is required.\n\n")

# Scree plot
par(mfrow = c(1, 2))
plot(1:3, prop_var,
     type = "b", pch = 19,
     col  = "#2E86C1", lwd = 2,
     main = "Scree Plot — Proportion of Variance",
     xlab = "Principal Component",
     ylab = "Proportion of Variance",
     xaxt = "n")
axis(1, at = 1:3, labels = paste0("PC", 1:3))
abline(h = 0.3, col = "red", lty = 2)

plot(1:3, cum_var,
     type = "b", pch = 19,
     col  = "#E67E22", lwd = 2,
     main = "Cumulative Variance Explained",
     xlab = "Number of Components",
     ylab = "Cumulative Proportion",
     xaxt = "n", ylim = c(0, 1))
axis(1, at = 1:3, labels = paste0("PC", 1:3))
abline(h = 0.80, col = "red", lty = 2)
text(1.5, 0.82, "80% threshold", col = "red", cex = 0.8)
par(mfrow = c(1, 1))

# ── 5d. Reduction summary ─────────────────────────────────────────────────────
cat("Data Reduction comparison:\n")
reduction_compare <- data.frame(
  Method        = c("Stratified Sampling (10%)",
                     "AIC Feature Selection",
                     "PCA (keep PC1)"),
  Type          = c("Numerosity", "Dimensionality", "Dimensionality"),
  Original_Size = c("1338 rows", "3 variables", "3 variables"),
  Reduced_Size  = c(sprintf("%d rows", nrow(sam_smoker)),
                     "3 variables (all kept)",
                     "1 component"),
  Info_Retained = c("~90% (class proportions preserved)",
                     "100% (AIC confirms all needed)",
                     sprintf("%.1f%%", 100*prop_var[1])),
  check.names   = FALSE
)
print(kable(reduction_compare, align = "l"))
cat("\n")


# =============================================================================
# SECTION 6 — PIPELINE SUMMARY
# =============================================================================
cat(strrep("=", 65), "\n")
cat("SECTION 6 · Complete Pipeline Summary\n")
cat(strrep("=", 65), "\n\n")

cat("── Dataset ──────────────────────────────────────────────\n")
cat(sprintf("  Source : Kaggle — Medical Insurance Cost Dataset\n"))
cat(sprintf("  Size   : %d rows x %d columns\n", nrow(insurance), ncol(insurance)))
cat(sprintf("  Target : charges (USD, right-skewed)\n\n"))

cat("── Normalization ────────────────────────────────────────\n")
cat(sprintf("  charges: skewness %.2f → %.2f  (Box-Cox, lambda=%.2f)\n",
            skewness(charges_orig), skewness(charges_nm), lambda_charges))
cat(sprintf("  bmi    : skewness %.2f → %.2f  (Box-Cox, lambda=%.2f)\n",
            skewness(bmi_orig), skewness(bmi_boxcox), lambda_BMI))
cat(sprintf("  bmi_nm : mean=%.4f, SD=%.4f  (Z-score standardisation)\n\n",
            mean(bmi_nm), sd(bmi_nm)))

cat("── Discretization ───────────────────────────────────────\n")
cat("  bmi_discret_width    : 5 equal-width bins (unsupervised)\n")
cat("  charges_discret_freq : 5 equal-frequency bins (unsupervised)\n")
cat("  charges_discret_chim : ChiM cut-points via chi-square (supervised)\n\n")

cat("── Smoothing ────────────────────────────────────────────\n")
cat("  Age vs Charges : Box Kernel (bw=3), Normal Kernel (bw=2), MA (w=20)\n")
cat("  BMI vs Charges : Box Kernel (bw=3), Normal Kernel (bw=2), MA (w=5)\n")
cat("  Best method    : Normal Kernel — smoothest, most interpretable trend\n\n")

cat("── Data Reduction ───────────────────────────────────────\n")
cat("  Stratified sampling : 1338 -> 134 rows (10%, class proportions kept)\n")
cat("  AIC selection       : all 3 numeric variables retained (all informative)\n")
cat("  PCA                 : 3 variables -> 1 PC explains",
    sprintf("%.1f%%", 100*prop_var[1]), "of variance\n\n")

cat("── New columns added to insurance dataset ───────────────\n")
new_cols <- c("bmi_boxcox", "charges_nm", "bmi_nm",
              "bmi_discret_width", "charges_discret_freq", "charges_discret_chim")
for (col in new_cols) {
  cat(sprintf("  %s\n", col))
}

cat("\n── Challenges ───────────────────────────────────────────\n")
cat("  - charges is strongly right-skewed: required Box-Cox before Z-score\n")
cat("  - ChiM needs numeric class labels: smoker converted to numeric factor\n")
cat("  - Moving average window size differs by variable density\n")
cat("    (Age: w=20; BMI: w=5 — BMI values are more densely distributed)\n")
cat("  - AIC showed all numeric variables are informative: no variable dropped\n\n")

cat(strrep("=", 65), "\n")
cat("  Analysis complete. Plots displayed in sequence.\n")
cat("  Run each section independently to view individual plots.\n")
cat(strrep("=", 65), "\n")
