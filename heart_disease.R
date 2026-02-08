## ==============================================================
## 0. Load required packages
## ==============================================================
library(dplyr)
library(tidyr)
library(ggplot2)
library(fastDummies)
library(psych)
library(kableExtra)
library(scales)

## ==============================================================
## 1. Load raw dataset and set column names
## ==============================================================
df_raw <- read.table(
  "processed.cleveland.data",
  sep        = ",",
  header     = FALSE,
  na.strings = "?"
)

colnames(df_raw) <- c(
  "age", "sex", "cp", "trestbps", "chol",
  "fbs", "restecg", "thalach", "exang",
  "oldpeak", "slope", "ca", "thal", "target"
)

## ==============================================================
## 2. Missing value analysis (raw data)
## ==============================================================
missing_percent <- colMeans(is.na(df_raw)) * 100
missing_df <- data.frame(
  Variable       = names(missing_percent),
  MissingPercent = as.numeric(missing_percent)
)
missing_df <- missing_df[order(-missing_df$MissingPercent), ]
print(missing_df)

## ==============================================================
## 3. Define mode function for categorical imputation
## ==============================================================
mode_func <- function(x) {
  ux <- unique(x[!is.na(x)])
  ux[which.max(tabulate(match(x, ux)))]
}

## ==============================================================
## 4. (FIX) DO NOT impute here (avoid leakage)
##    Imputation will be done AFTER train/test split (Step 10B)
## ==============================================================
df_clean <- df_raw

## ==============================================================
## 5. Filter numeric variables to clinically reasonable ranges
## ==============================================================
df_clean <- df_clean[
  with(df_clean,
       age      >= 18  & age      <= 100 &
         trestbps >= 80  & trestbps <= 220 &
         chol     >= 100 & chol     <= 600 &
         thalach  >= 50  & thalach  <= 250 &
         oldpeak  >= 0   & oldpeak  <= 6
  ),
]

## ==============================================================
## 6. Remove invalid categorical levels
##    (IMPORTANT FIX: do this BEFORE factor conversion)
##    (FIX) allow NA for ca/thal here; will be imputed later
## ==============================================================
df_clean <- df_clean[
  with(df_clean,
       sex     %in% c(0, 1) &
         cp      %in% c(1, 2, 3, 4) &
         fbs     %in% c(0, 1) &
         restecg %in% c(0, 1, 2) &
         exang   %in% c(0, 1) &
         slope   %in% c(1, 2, 3) &
         (is.na(ca)   | ca   %in% c(0, 1, 2, 3)) &
         (is.na(thal) | thal %in% c(3, 6, 7))
  ),
]

## ==============================================================
## 7. Remove duplicate records
## ==============================================================
df_clean <- df_clean[!duplicated(df_clean), ]

## ==============================================================
## 8. Convert categorical columns to factors (after cleaning)
## ==============================================================
df_clean$sex      <- as.factor(df_clean$sex)
df_clean$cp       <- as.factor(df_clean$cp)
df_clean$fbs      <- as.factor(df_clean$fbs)
df_clean$restecg  <- as.factor(df_clean$restecg)
df_clean$exang    <- as.factor(df_clean$exang)
df_clean$slope    <- as.factor(df_clean$slope)
df_clean$ca       <- as.factor(df_clean$ca)
df_clean$thal     <- as.factor(df_clean$thal)
df_clean$target   <- as.factor(df_clean$target)

## ==============================================================
## 9. Create binary target variable (0 = healthy, 1 = disease)
## ==============================================================
df_clean$target_num <- as.numeric(as.character(df_clean$target))
df_clean$target_bin <- ifelse(df_clean$target_num == 0, 0, 1)
df_clean$target_bin <- as.factor(df_clean$target_bin)
df_clean$target_num <- NULL

print(table(df_clean$target, df_clean$target_bin))

## ==============================================================
## 10. Train–Test Split with stratified sampling (and shuffle)
## ==============================================================
set.seed(123)

idx_class0 <- which(df_clean$target_bin == 0)
idx_class1 <- which(df_clean$target_bin == 1)

train_size0 <- floor(0.8 * length(idx_class0))
train_size1 <- floor(0.8 * length(idx_class1))

train_idx0 <- sample(idx_class0, train_size0)
train_idx1 <- sample(idx_class1, train_size1)

train_idx <- sample(c(train_idx0, train_idx1))  # shuffle

train_data <- df_clean[train_idx, ]
test_data  <- df_clean[-train_idx, ]

print(prop.table(table(train_data$target_bin)))
print(prop.table(table(test_data$target_bin)))

## ==============================================================
## 10B. (FIX) Impute missing values in 'ca' and 'thal' using TRAIN mode only
## ==============================================================
mode_ca_train   <- mode_func(train_data$ca)
mode_thal_train <- mode_func(train_data$thal)

train_data$ca[is.na(train_data$ca)]     <- mode_ca_train
train_data$thal[is.na(train_data$thal)] <- mode_thal_train

test_data$ca[is.na(test_data$ca)]       <- mode_ca_train
test_data$thal[is.na(test_data$thal)]   <- mode_thal_train

## ==============================================================
## 10C. (NEW) Add 3 engineered features (AFTER impute, before scaling/encoding)
##      1) oldpeak × exang
##      2) ca × oldpeak
##      3) exercise risk score = exang + I(oldpeak>=1) + I(slope in {2,3})
## ==============================================================
# numeric versions needed for formulas
train_exang_num <- as.numeric(as.character(train_data$exang))
test_exang_num  <- as.numeric(as.character(test_data$exang))

train_oldpeak_num <- as.numeric(train_data$oldpeak)
test_oldpeak_num  <- as.numeric(test_data$oldpeak)

train_ca_num <- as.numeric(as.character(train_data$ca))
test_ca_num  <- as.numeric(as.character(test_data$ca))

train_slope_num <- as.numeric(as.character(train_data$slope))
test_slope_num  <- as.numeric(as.character(test_data$slope))

# (1) Interaction: ST depression × exercise-induced angina
train_data$oldpeak_exang_interact <- train_oldpeak_num * train_exang_num
test_data$oldpeak_exang_interact  <- test_oldpeak_num  * test_exang_num

# (2) Combined: number of vessels × ST depression
train_data$ca_oldpeak_combo <- train_ca_num * train_oldpeak_num
test_data$ca_oldpeak_combo  <- test_ca_num  * test_oldpeak_num

# (3) Exercise risk score components
train_oldpeak_high_bin <- ifelse(train_oldpeak_num >= 1, 1, 0)
test_oldpeak_high_bin  <- ifelse(test_oldpeak_num  >= 1, 1, 0)

train_slope_bad_bin <- ifelse(train_slope_num %in% c(2, 3), 1, 0)  # flat/down = 1
test_slope_bad_bin  <- ifelse(test_slope_num  %in% c(2, 3), 1, 0)

train_data$exercise_risk_score <- train_exang_num + train_oldpeak_high_bin + train_slope_bad_bin
test_data$exercise_risk_score  <- test_exang_num  + test_oldpeak_high_bin  + test_slope_bad_bin

## ==============================================================
## 11. Normalize numeric variables WITHOUT leakage  (OPTION A)
##     (fit scaler on train, apply to test)
## ==============================================================
# ADD the 3 new numeric columns here so they also get normalized
columns_to_normalize <- c(
  "trestbps", "chol", "thalach", "oldpeak", "age",
  "oldpeak_exang_interact", "ca_oldpeak_combo", "exercise_risk_score"
)

## اطمینان از عددی بودن
for (cc in columns_to_normalize) {
  train_data[[cc]] <- as.numeric(train_data[[cc]])
  test_data[[cc]]  <- as.numeric(test_data[[cc]])
}

## پارامترهای نرمال‌سازی فقط از train
train_means <- sapply(train_data[, columns_to_normalize, drop = FALSE], mean, na.rm = TRUE)
train_sds   <- sapply(train_data[, columns_to_normalize, drop = FALSE], sd,   na.rm = TRUE)

## scale استاندارد با پارامترهای train
train_norm_mat <- scale(
  train_data[, columns_to_normalize, drop = FALSE],
  center = train_means,
  scale  = train_sds
)

test_norm_mat <- scale(
  test_data[, columns_to_normalize, drop = FALSE],
  center = train_means,
  scale  = train_sds
)

train_norm <- as.data.frame(train_norm_mat)
test_norm  <- as.data.frame(test_norm_mat)

colnames(train_norm) <- paste0(columns_to_normalize, "_norm")
colnames(test_norm)  <- paste0(columns_to_normalize, "_norm")

train_final <- cbind(train_data, train_norm)
test_final  <- cbind(test_data,  test_norm)

## --- sanity check: نرمال‌ها نباید ثابت باشند
cat("\nUnique counts of *_norm in TRAIN:\n")
print(sapply(train_final[paste0(columns_to_normalize, "_norm")], function(z) length(unique(z))))

## ==============================================================
## 12. One-Hot Encoding without mismatch (fit on train levels)
##     (FIX: include fbs too)
## ==============================================================
# Ensure test factor levels match train factor levels
cat_cols <- c("sex", "cp", "restecg", "exang", "slope", "ca", "thal", "fbs", "target", "target_bin")
for (cc in cat_cols) {
  if (cc %in% colnames(train_final)) {
    train_final[[cc]] <- factor(train_final[[cc]])
    test_final[[cc]]  <- factor(test_final[[cc]], levels = levels(train_final[[cc]]))
  }
}

# Create design matrices (drop intercept)
x_train <- model.matrix(
  ~ sex + cp + restecg + exang + slope + ca + thal + fbs - 1,
  data = train_final
)
x_test <- model.matrix(
  ~ sex + cp + restecg + exang + slope + ca + thal + fbs - 1,
  data = test_final
)

## ==============================================================
## 12B. (FIX) Build encoded datasets for modeling:
##      keep ONLY normalized numeric columns (no duplicates)
##      and remove 'target' from features later in Phase 2
## ==============================================================
# Keep: target/target_bin + ONLY _norm numeric columns
norm_cols <- paste0(columns_to_normalize, "_norm")
keep_cols <- c(
  setdiff(colnames(train_final), c("sex","cp","restecg","exang","slope","ca","thal","fbs")),
  norm_cols
)

# Remove raw numeric columns from keep_cols (avoid duplicates)
keep_cols <- setdiff(keep_cols, columns_to_normalize)

train_encoded <- cbind(train_final[, keep_cols, drop = FALSE], as.data.frame(x_train))
test_encoded  <- cbind(test_final[,  keep_cols, drop = FALSE], as.data.frame(x_test))

## ==============================================================
## 12C. (NEW) Build "Original + OneHot" encoded datasets (NO normalization)
##      شامل داده‌های اصلی خام + one-hot + 3 ستون جدید خام
## ==============================================================
raw_numeric_cols <- c(
  "age","trestbps","chol","thalach","oldpeak",
  "oldpeak_exang_interact","ca_oldpeak_combo","exercise_risk_score"
)

keep_cols_raw_enc <- c(
  "target","target_bin",
  raw_numeric_cols
)

train_encoded_raw <- cbind(train_final[, keep_cols_raw_enc, drop = FALSE], as.data.frame(x_train))
test_encoded_raw  <- cbind(test_final[,  keep_cols_raw_enc, drop = FALSE], as.data.frame(x_test))

## ==============================================================
## 13. Save final datasets
## ==============================================================
write.csv(train_final,   "train_final_cleveland_dataset.csv",  row.names = FALSE)
write.csv(test_final,    "test_final_cleveland_dataset.csv",   row.names = FALSE)

write.csv(train_encoded, "train_cleveland_encoded.csv",        row.names = FALSE)
write.csv(test_encoded,  "test_cleveland_encoded.csv",         row.names = FALSE)

# NEW third output (Original + OneHot, no normalization)
write.csv(train_encoded_raw, "train_cleveland_encoded_raw.csv", row.names = FALSE)
write.csv(test_encoded_raw,  "test_cleveland_encoded_raw.csv",  row.names = FALSE)

## Quick sanity checks
cat("\nTrain (final) class distribution:\n")
print(prop.table(table(train_final$target_bin)))

cat("\nTest (final) class distribution:\n")
print(prop.table(table(test_final$target_bin)))

cat("\nEncoded train/test column match (normalized encoded):\n")
print(identical(colnames(train_encoded), colnames(test_encoded)))

cat("\nEncoded train/test column match (raw+onehot encoded):\n")
print(identical(colnames(train_encoded_raw), colnames(test_encoded_raw)))

## ==============================================================
## PHASE 2 - Logistic Regression 1 (CV + Hyperparameter Tuning)
## RAW numeric (no external scaling) + one-hot categorical
## Target: target_bin only (0/1)
## FIX: Threshold selected by Youden J from OOF predictions (NO leakage)
## Output: logistic_glmnet_cv_predictions.csv
## ==============================================================

## 0) Load required packages (install-if-missing for glmnet)
library(dplyr)
library(caret)
library(ROCR)

if (!requireNamespace("glmnet", quietly = TRUE)) {
  cat("\n⚠️ Package 'glmnet' is not installed.\n")
  cat("Installing glmnet...\n")
  install.packages("glmnet")
}
library(glmnet)

## 1) Read Phase-1 encoded RAW datasets (raw numeric + one-hot)
train_path <- "train_cleveland_encoded_raw.csv"
test_path  <- "test_cleveland_encoded_raw.csv"

if (!file.exists(train_path) || !file.exists(test_path)) {
  stop("❌ Encoded RAW CSV files not found. Make sure these exist in your working directory:\n",
       " - train_cleveland_encoded_raw.csv\n",
       " - test_cleveland_encoded_raw.csv\n",
       "Tip: setwd() to the folder where Phase-1 outputs were saved.")
}

train_encoded <- read.csv(train_path, stringsAsFactors = FALSE)
test_encoded  <- read.csv(test_path,  stringsAsFactors = FALSE)

cat("\n✅ Loaded:\n", train_path, "\n", test_path, "\n")

## 2) Sanity checks
stopifnot("target_bin" %in% colnames(train_encoded))
stopifnot("target_bin" %in% colnames(test_encoded))

## 3) Build feature matrix: drop target columns only
drop_cols <- intersect(c("target", "target_bin"), colnames(train_encoded))
feature_cols <- setdiff(colnames(train_encoded), drop_cols)

## Ensure the 3 engineered features exist
engineered_cols <- c("oldpeak_exang_interact", "ca_oldpeak_combo", "exercise_risk_score")
missing_eng <- setdiff(engineered_cols, colnames(train_encoded))
if (length(missing_eng) > 0) {
  stop("❌ Missing engineered feature(s) in training file: ",
       paste(missing_eng, collapse = ", "),
       "\nRun Phase 1 updated preprocessing to generate raw+encoded outputs including these columns.")
}
cat("\n✅ Engineered features detected:\n")
print(engineered_cols)

## Safety: ensure train/test have same feature columns (align if needed)
test_feature_cols <- setdiff(colnames(test_encoded), drop_cols)
if (!identical(feature_cols, test_feature_cols)) {
  all_feat <- union(feature_cols, test_feature_cols)
  
  for (cc in setdiff(all_feat, colnames(train_encoded))) train_encoded[[cc]] <- 0
  for (cc in setdiff(all_feat, colnames(test_encoded)))  test_encoded[[cc]]  <- 0
  
  feature_cols <- all_feat
  train_encoded <- train_encoded[, c(drop_cols, feature_cols), drop = FALSE]
  test_encoded  <- test_encoded[,  c(drop_cols, feature_cols), drop = FALSE]
  
  cat("\n⚠️ Train/Test columns were misaligned. Aligned by union + zero-fill.\n")
}

train_x <- train_encoded[, feature_cols, drop = FALSE]
test_x  <- test_encoded[,  feature_cols, drop = FALSE]

## Ensure numeric matrix for glmnet/caret
train_x[] <- lapply(train_x, function(z) as.numeric(z))
test_x[]  <- lapply(test_x,  function(z) as.numeric(z))

## 4) Target: ONLY target_bin (0/1)
train_y01 <- factor(as.character(train_encoded$target_bin), levels = c("0","1"))
test_y01  <- factor(as.character(test_encoded$target_bin),  levels = c("0","1"))

cat("\nClass distribution (TRAIN):\n")
print(prop.table(table(train_y01)))
cat("\nClass distribution (TEST):\n")
print(prop.table(table(test_y01)))

## caret requires valid factor names; map 0/1 -> class0/class1 internally
train_y <- factor(ifelse(train_y01 == "1", "class1", "class0"), levels = c("class0","class1"))
test_y  <- factor(ifelse(test_y01  == "1", "class1", "class0"), levels = c("class0","class1"))

## 5) CV control (5-fold) and optimize by ROC
set.seed(2025)
ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

## 6) Hyperparameter grid for glmnet
grid <- expand.grid(
  alpha  = c(0, 0.25, 0.5, 0.75, 1),
  lambda = 10^seq(-4, 1, length.out = 30)
)

## 7) Train tuned model with CV
glmnet_cv <- train(
  x = train_x,
  y = train_y,
  method = "glmnet",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = grid,
  family = "binomial",
  standardize = TRUE
)

cat("\n================ Tuned Logistic Regression (glmnet) ================\n")
print(glmnet_cv)
cat("\nBest hyperparameters (alpha, lambda):\n")
print(glmnet_cv$bestTune)

## 8) Predict probabilities: P(target_bin=1) == P(class1)
##    - train_prob here is from the final fitted model on full TRAIN (OK for reporting)
train_prob <- predict(glmnet_cv, newdata = train_x, type = "prob")[, "class1"]
test_prob  <- predict(glmnet_cv, newdata = test_x,  type = "prob")[, "class1"]

## 9) Metrics function: Accuracy, Recall, Precision, Specificity, F1
calc_metrics <- function(y_true01_factor, prob, thr = 0.5) {
  y_true <- as.numeric(as.character(y_true01_factor))  # 0/1
  y_hat  <- ifelse(prob >= thr, 1, 0)
  
  TP <- sum(y_true == 1 & y_hat == 1)
  TN <- sum(y_true == 0 & y_hat == 0)
  FP <- sum(y_true == 0 & y_hat == 1)
  FN <- sum(y_true == 1 & y_hat == 0)
  
  accuracy    <- (TP + TN) / (TP + TN + FP + FN)
  recall      <- ifelse((TP + FN) == 0, NA, TP / (TP + FN))          # Sensitivity
  specificity <- ifelse((TN + FP) == 0, NA, TN / (TN + FP))
  precision   <- ifelse((TP + FP) == 0, NA, TP / (TP + FP))
  f1          <- ifelse(is.na(precision) || is.na(recall) || (precision + recall)==0,
                        NA, 2 * precision * recall / (precision + recall))
  
  cm <- matrix(c(TN, FP, FN, TP), nrow = 2, byrow = TRUE,
               dimnames = list("Actual" = c("0","1"),
                               "Predicted" = c("0","1")))
  
  metrics <- data.frame(
    threshold   = thr,
    accuracy    = accuracy,
    recall      = recall,
    precision   = precision,
    specificity = specificity,
    f1          = f1,
    TP = TP, TN = TN, FP = FP, FN = FN
  )
  
  list(cm = cm, metrics = metrics)
}

report_threshold <- function(y, prob, thr, label="") {
  res <- calc_metrics(y, prob, thr)
  cat("\n----------------", label, "Threshold =", thr, "----------------\n")
  print(res$cm)
  print(res$metrics)
}

## Optional: report common thresholds
report_threshold(train_y01, train_prob, 0.2, "TRAIN (final model)")
report_threshold(train_y01, train_prob, 0.5, "TRAIN (final model)")
report_threshold(test_y01,  test_prob,  0.2, "TEST")
report_threshold(test_y01,  test_prob,  0.5, "TEST")

## 10) Choose best threshold using Youden J from OOF predictions (NO leakage)
##     Use glmnet_cv$pred (out-of-fold) at the BEST alpha/lambda only.
roc_find_best_thr <- function(y_true01_factor, prob) {
  y_num <- as.numeric(as.character(y_true01_factor))
  pred_obj <- prediction(predictions = prob, labels = y_num)
  perf <- performance(pred_obj, "tpr", "fpr")
  
  tpr <- perf@y.values[[1]]
  fpr <- perf@x.values[[1]]
  thr <- perf@alpha.values[[1]]
  
  ok <- !is.na(thr)
  tpr <- tpr[ok]; fpr <- fpr[ok]; thr <- thr[ok]
  
  J <- tpr - fpr
  best_i <- which.max(J)
  
  list(best_threshold = thr[best_i], best_J = J[best_i],
       best_tpr = tpr[best_i], best_fpr = fpr[best_i])
}

## ---- Extract OOF predictions for best tune
best_alpha  <- glmnet_cv$bestTune$alpha
best_lambda <- glmnet_cv$bestTune$lambda

pred_oof <- glmnet_cv$pred %>%
  filter(alpha == best_alpha, lambda == best_lambda) %>%
  arrange(rowIndex)

## Sanity check: should cover all training rows
if (nrow(pred_oof) != nrow(train_x)) {
  cat("\n⚠️ OOF rows:", nrow(pred_oof), " | Train rows:", nrow(train_x), "\n")
  cat("This can happen if some rows were dropped in resampling. Investigate if needed.\n")
}

oof_prob <- pred_oof$class1
oof_y01  <- train_y01[pred_oof$rowIndex]

best_thr_obj <- roc_find_best_thr(oof_y01, oof_prob)
best_thr <- best_thr_obj$best_threshold

cat("\n================ Best threshold from OOF ROC (Youden J) ================\n")
print(best_thr_obj)

## 11) TEST performance using OOF-selected threshold
best_test <- calc_metrics(test_y01, test_prob, best_thr)
cat("\n================ TEST performance using OOF-selected threshold ================\n")
print(best_test$cm)
print(best_test$metrics)

## 12) ROC + AUC (TRAIN/TEST) using ROCR
cat("\n================ ROC/AUC ================\n")

# TRAIN AUC (final model probabilities)
tr_pred <- prediction(train_prob, as.numeric(as.character(train_y01)))
tr_perf <- performance(tr_pred, "tpr", "fpr")
plot(tr_perf, main = "ROC - TRAIN (Tuned Logistic / glmnet) [RAW numeric + OneHot]")
tr_auc <- performance(tr_pred, "auc")@y.values[[1]]
cat("TRAIN AUC:", tr_auc, "\n")

# TEST AUC
ts_pred <- prediction(test_prob, as.numeric(as.character(test_y01)))
ts_perf <- performance(ts_pred, "tpr", "fpr")
plot(ts_perf, main = "ROC - TEST (Tuned Logistic / glmnet) [RAW numeric + OneHot]")
ts_auc <- performance(ts_pred, "auc")@y.values[[1]]
cat("TEST AUC:", ts_auc, "\n")

## 13) Save outputs for reporting
out_df <- data.frame(
  set  = c(rep("train", length(train_prob)), rep("test", length(test_prob))),
  y    = c(as.numeric(as.character(train_y01)), as.numeric(as.character(test_y01))),
  prob = c(train_prob, test_prob)
)
write.csv(out_df, "logistic_glmnet_cv_predictions.csv", row.names = FALSE)
cat("\nSaved: logistic_glmnet_cv_predictions.csv\n")


## ==============================================================
## PHASE 2 - Logistic Regression 2 (CV + Hyperparameter Tuning)
## INPUT: train_cleveland_encoded.csv / test_cleveland_encoded.csv
## Features: normalized numeric (*_norm) + one-hot
##
## ADDITION: Feature Selection (FS) with LASSO on TRAIN only (no leakage)
## Then tune glmnet on selected features using caret CV (ROC metric)
##
## OUTPUTS:
## 1) logistic_glmnet_cv_predictions.csv
## 2) selected_features_lasso.csv
## 3) lasso_coefficients.csv
## ==============================================================

## 0) Packages
library(dplyr)
library(caret)
library(ROCR)

if (!requireNamespace("glmnet", quietly = TRUE)) {
  cat("\n⚠️ Package 'glmnet' is not installed.\nInstalling glmnet...\n")
  install.packages("glmnet")
}
library(glmnet)

## 1) Read Phase-1 encoded datasets (normalized + one-hot)
train_path <- "train_cleveland_encoded.csv"
test_path  <- "test_cleveland_encoded.csv"

if (!file.exists(train_path) || !file.exists(test_path)) {
  stop("❌ Encoded CSV files not found. Make sure these exist in your working directory:\n",
       " - train_cleveland_encoded.csv\n",
       " - test_cleveland_encoded.csv\n")
}

train_encoded <- read.csv(train_path, stringsAsFactors = TRUE)
test_encoded  <- read.csv(test_path,  stringsAsFactors = TRUE)

cat("\n✅ Loaded:\n", train_path, "\n", test_path, "\n")

## 2) Sanity checks
stopifnot("target_bin" %in% colnames(train_encoded))
stopifnot("target_bin" %in% colnames(test_encoded))

## 3) Build feature matrix:
##    drop target columns + drop raw numeric columns (keep *_norm + one-hot)
drop_cols <- intersect(c("target", "target_bin"), colnames(train_encoded))

raw_numeric_candidates <- c(
  "age","trestbps","chol","thalach","oldpeak",
  "oldpeak_exang_interact","ca_oldpeak_combo","exercise_risk_score"
)

feature_cols <- setdiff(colnames(train_encoded), drop_cols)
feature_cols <- setdiff(feature_cols, raw_numeric_candidates)

## check *_norm exists
norm_cols <- grep("_norm$", colnames(train_encoded), value = TRUE)
if (length(norm_cols) == 0) {
  warning("No *_norm columns detected in encoded CSV. Check Phase 1 outputs.")
}

## Ensure engineered features are included (prefer *_norm versions)
engineered_norm_cols <- c(
  "oldpeak_exang_interact_norm",
  "ca_oldpeak_combo_norm",
  "exercise_risk_score_norm"
)

missing_eng_norm <- setdiff(engineered_norm_cols, colnames(train_encoded))
if (length(missing_eng_norm) > 0) {
  stop("❌ Missing engineered *_norm feature(s) in training encoded file: ",
       paste(missing_eng_norm, collapse = ", "),
       "\nRun Phase 1 updated preprocessing so these engineered features are normalized and included.")
}

cat("\n✅ Engineered normalized features detected:\n")
print(engineered_norm_cols)

train_x <- train_encoded[, feature_cols, drop = FALSE]
test_x  <- test_encoded[,  feature_cols, drop = FALSE]

## 4) Target: ONLY target_bin (0/1)
train_y01 <- factor(as.character(train_encoded$target_bin), levels = c("0","1"))
test_y01  <- factor(as.character(test_encoded$target_bin),  levels = c("0","1"))

cat("\nClass distribution (TRAIN):\n")
print(prop.table(table(train_y01)))
cat("\nClass distribution (TEST):\n")
print(prop.table(table(test_y01)))

## caret twoClassSummary needs class labels
train_y <- factor(ifelse(train_y01 == "1", "class1", "class0"), levels = c("class0","class1"))
test_y  <- factor(ifelse(test_y01  == "1", "class1", "class0"), levels = c("class0","class1"))

## Make sure X is numeric (glmnet requires numeric matrix)
train_x[] <- lapply(train_x, function(z) as.numeric(as.character(z)))
test_x[]  <- lapply(test_x,  function(z) as.numeric(as.character(z)))

## ==============================================================
## 5) Feature Selection (FS) with LASSO on TRAIN only (no leakage)
##    - use cv.glmnet with alpha=1
##    - choose lambda.1se (more conservative) to reduce overfitting
## ==============================================================
set.seed(2025)

x_mat <- as.matrix(train_x)
y_num <- as.numeric(as.character(train_y01))  # 0/1 for glmnet

lasso_cv <- cv.glmnet(
  x = x_mat,
  y = y_num,
  family = "binomial",
  alpha = 1,
  nfolds = 5,
  type.measure = "auc",
  standardize = FALSE  # data already normalized; one-hot is 0/1
)

best_lambda_fs <- lasso_cv$lambda.1se
cat("\n================ LASSO FS (cv.glmnet) ================\n")
cat("Chosen lambda (1se):", best_lambda_fs, "\n")
cat("lambda.min:", lasso_cv$lambda.min, "\n")

coef_fs <- coef(lasso_cv, s = best_lambda_fs)
coef_df <- data.frame(
  feature = rownames(coef_fs),
  coef = as.numeric(coef_fs),
  stringsAsFactors = FALSE
)

## selected features = non-zero coefficients excluding intercept
selected_features <- coef_df %>%
  filter(feature != "(Intercept)", coef != 0) %>%
  pull(feature)

## Fallback: if too aggressive and selects none, use lambda.min
if (length(selected_features) == 0) {
  cat("\n⚠️ lambda.1se selected 0 features. Falling back to lambda.min.\n")
  best_lambda_fs <- lasso_cv$lambda.min
  coef_fs <- coef(lasso_cv, s = best_lambda_fs)
  coef_df <- data.frame(
    feature = rownames(coef_fs),
    coef = as.numeric(coef_fs),
    stringsAsFactors = FALSE
  )
  selected_features <- coef_df %>%
    filter(feature != "(Intercept)", coef != 0) %>%
    pull(feature)
}

cat("\nSelected features count:", length(selected_features), "\n")
print(head(selected_features, 30))

write.csv(data.frame(selected_feature = selected_features),
          "selected_features_lasso.csv", row.names = FALSE)
write.csv(coef_df, "lasso_coefficients.csv", row.names = FALSE)
cat("\nSaved: selected_features_lasso.csv\nSaved: lasso_coefficients.csv\n")

## Subset train/test by selected features
## (make sure they exist in both)
selected_features <- intersect(selected_features, colnames(train_x))
train_x_fs <- train_x[, selected_features, drop = FALSE]
test_x_fs  <- test_x[,  selected_features, drop = FALSE]

## ==============================================================
## 6) CV control (5-fold) and optimize by ROC (same structure)
## ==============================================================
ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

## 7) Hyperparameter grid for glmnet
grid <- expand.grid(
  alpha  = c(0, 0.25, 0.5, 0.75, 1),
  lambda = 10^seq(-4, 1, length.out = 30)
)

## 8) Train tuned model with CV on FS-selected features
glmnet_cv <- train(
  x = train_x_fs,
  y = train_y,
  method = "glmnet",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = grid
)

cat("\n================ Tuned Logistic Regression (glmnet) [FS + CV] ================\n")
print(glmnet_cv)
cat("\nBest hyperparameters (alpha, lambda):\n")
print(glmnet_cv$bestTune)

## 9) Predict probabilities
train_prob <- predict(glmnet_cv, newdata = train_x_fs, type = "prob")[, "class1"]
test_prob  <- predict(glmnet_cv, newdata = test_x_fs,  type = "prob")[, "class1"]

cat("\nHead of predicted probabilities (TRAIN):\n")
print(head(train_prob))
cat("\nHead of predicted probabilities (TEST):\n")
print(head(test_prob))

## 10) Metrics function
calc_metrics <- function(y_true01_factor, prob, thr = 0.5) {
  y_true <- as.numeric(as.character(y_true01_factor))  # 0/1
  y_hat  <- ifelse(prob >= thr, 1, 0)
  
  TP <- sum(y_true == 1 & y_hat == 1)
  TN <- sum(y_true == 0 & y_hat == 0)
  FP <- sum(y_true == 0 & y_hat == 1)
  FN <- sum(y_true == 1 & y_hat == 0)
  
  accuracy    <- (TP + TN) / (TP + TN + FP + FN)
  recall      <- ifelse((TP + FN) == 0, NA, TP / (TP + FN))
  specificity <- ifelse((TN + FP) == 0, NA, TN / (TN + FP))
  precision   <- ifelse((TP + FP) == 0, NA, TP / (TP + FP))
  f1          <- ifelse(is.na(precision) || is.na(recall) || (precision + recall) == 0,
                        NA, 2 * precision * recall / (precision + recall))
  
  cm <- matrix(c(TN, FP, FN, TP), nrow = 2, byrow = TRUE,
               dimnames = list("Actual" = c("0","1"),
                               "Predicted" = c("0","1")))
  
  metrics <- data.frame(
    threshold   = thr,
    accuracy    = accuracy,
    recall      = recall,
    precision   = precision,
    specificity = specificity,
    f1          = f1,
    TP = TP, TN = TN, FP = FP, FN = FN
  )
  
  list(cm = cm, metrics = metrics)
}

report_threshold <- function(y, prob, thr, label="") {
  res <- calc_metrics(y, prob, thr)
  cat("\n----------------", label, "Threshold =", thr, "----------------\n")
  print(res$cm)
  print(res$metrics)
}

## Report thresholds
report_threshold(train_y01, train_prob, 0.2, "TRAIN")
report_threshold(train_y01, train_prob, 0.5, "TRAIN")
report_threshold(test_y01,  test_prob,  0.2, "TEST")
report_threshold(test_y01,  test_prob,  0.5, "TEST")

## 11) Best threshold on TRAIN using Youden J
roc_find_best_thr <- function(y_true01_factor, prob) {
  y_num <- as.numeric(as.character(y_true01_factor))
  pred_obj <- prediction(predictions = prob, labels = y_num)
  perf <- performance(pred_obj, "tpr", "fpr")
  
  tpr <- perf@y.values[[1]]
  fpr <- perf@x.values[[1]]
  thr <- perf@alpha.values[[1]]
  
  ok <- !is.na(thr)
  tpr <- tpr[ok]; fpr <- fpr[ok]; thr <- thr[ok]
  
  J <- tpr - fpr
  best_i <- which.max(J)
  
  list(best_threshold = thr[best_i], best_J = J[best_i],
       best_tpr = tpr[best_i], best_fpr = fpr[best_i])
}

best_thr_obj <- roc_find_best_thr(train_y01, train_prob)
best_thr <- best_thr_obj$best_threshold

cat("\n================ Best threshold from TRAIN ROC (Youden J) ================\n")
print(best_thr_obj)

best_test <- calc_metrics(test_y01, test_prob, best_thr)
cat("\n================ TEST performance using TRAIN-selected threshold ================\n")
print(best_test$cm)
print(best_test$metrics)

## 12) ROC + AUC (TRAIN/TEST)
cat("\n================ ROC/AUC ================\n")

tr_pred <- prediction(train_prob, as.numeric(as.character(train_y01)))
tr_perf <- performance(tr_pred, "tpr", "fpr")
plot(tr_perf, main = "ROC - TRAIN (Tuned Logistic / glmnet) [FS + CV]")
tr_auc <- performance(tr_pred, "auc")@y.values[[1]]
cat("TRAIN AUC:", tr_auc, "\n")

ts_pred <- prediction(test_prob, as.numeric(as.character(test_y01)))
ts_perf <- performance(ts_pred, "tpr", "fpr")
plot(ts_perf, main = "ROC - TEST (Tuned Logistic / glmnet) [FS + CV]")
ts_auc <- performance(ts_pred, "auc")@y.values[[1]]
cat("TEST AUC:", ts_auc, "\n")

## 13) Save predictions output (same as before)
out_df <- data.frame(
  set  = c(rep("train", length(train_prob)), rep("test", length(test_prob))),
  y    = c(as.numeric(as.character(train_y01)), as.numeric(as.character(test_y01))),
  prob = c(train_prob, test_prob)
)
write.csv(out_df, "logistic_glmnet_cv_predictions.csv", row.names = FALSE)
cat("\nSaved: logistic_glmnet_cv_predictions.csv\n")


## ==============================================================
## PHASE 2 - Logistic Regression 1 (CV + Hyperparameter Tuning)
## RAW numeric (no external scaling) + one-hot categorical
## Target: target_bin only (0/1)
## FIX: Threshold selected by Youden J from OOF predictions (NO leakage)
## Output: logistic_glmnet_cv_predictions.csv
## ==============================================================

## 0) Load required packages (install-if-missing for glmnet)
library(dplyr)
library(caret)
library(ROCR)

if (!requireNamespace("glmnet", quietly = TRUE)) {
  cat("\n⚠️ Package 'glmnet' is not installed.\n")
  cat("Installing glmnet...\n")
  install.packages("glmnet")
}
library(glmnet)

## 1) Read Phase-1 encoded RAW datasets (raw numeric + one-hot)
train_path <- "train_cleveland_encoded_raw.csv"
test_path  <- "test_cleveland_encoded_raw.csv"

if (!file.exists(train_path) || !file.exists(test_path)) {
  stop("❌ Encoded RAW CSV files not found. Make sure these exist in your working directory:\n",
       " - train_cleveland_encoded_raw.csv\n",
       " - test_cleveland_encoded_raw.csv\n",
       "Tip: setwd() to the folder where Phase-1 outputs were saved.")
}

train_encoded <- read.csv(train_path, stringsAsFactors = FALSE)
test_encoded  <- read.csv(test_path,  stringsAsFactors = FALSE)

cat("\n✅ Loaded:\n", train_path, "\n", test_path, "\n")

## 2) Sanity checks
stopifnot("target_bin" %in% colnames(train_encoded))
stopifnot("target_bin" %in% colnames(test_encoded))

## 3) Build feature matrix: drop target columns only
drop_cols <- intersect(c("target", "target_bin"), colnames(train_encoded))
feature_cols <- setdiff(colnames(train_encoded), drop_cols)

## Ensure the 3 engineered features exist
engineered_cols <- c("oldpeak_exang_interact", "ca_oldpeak_combo", "exercise_risk_score")
missing_eng <- setdiff(engineered_cols, colnames(train_encoded))
if (length(missing_eng) > 0) {
  stop("❌ Missing engineered feature(s) in training file: ",
       paste(missing_eng, collapse = ", "),
       "\nRun Phase 1 updated preprocessing to generate raw+encoded outputs including these columns.")
}
cat("\n✅ Engineered features detected:\n")
print(engineered_cols)

## Safety: ensure train/test have same feature columns (align if needed)
test_feature_cols <- setdiff(colnames(test_encoded), drop_cols)
if (!identical(feature_cols, test_feature_cols)) {
  all_feat <- union(feature_cols, test_feature_cols)
  
  for (cc in setdiff(all_feat, colnames(train_encoded))) train_encoded[[cc]] <- 0
  for (cc in setdiff(all_feat, colnames(test_encoded)))  test_encoded[[cc]]  <- 0
  
  feature_cols <- all_feat
  train_encoded <- train_encoded[, c(drop_cols, feature_cols), drop = FALSE]
  test_encoded  <- test_encoded[,  c(drop_cols, feature_cols), drop = FALSE]
  
  cat("\n⚠️ Train/Test columns were misaligned. Aligned by union + zero-fill.\n")
}

train_x <- train_encoded[, feature_cols, drop = FALSE]
test_x  <- test_encoded[,  feature_cols, drop = FALSE]

## Ensure numeric matrix for glmnet/caret
train_x[] <- lapply(train_x, function(z) as.numeric(z))
test_x[]  <- lapply(test_x,  function(z) as.numeric(z))

## 4) Target: ONLY target_bin (0/1)
train_y01 <- factor(as.character(train_encoded$target_bin), levels = c("0","1"))
test_y01  <- factor(as.character(test_encoded$target_bin),  levels = c("0","1"))

cat("\nClass distribution (TRAIN):\n")
print(prop.table(table(train_y01)))
cat("\nClass distribution (TEST):\n")
print(prop.table(table(test_y01)))

## caret requires valid factor names; map 0/1 -> class0/class1 internally
train_y <- factor(ifelse(train_y01 == "1", "class1", "class0"), levels = c("class0","class1"))
test_y  <- factor(ifelse(test_y01  == "1", "class1", "class0"), levels = c("class0","class1"))

## 5) CV control (5-fold) and optimize by ROC
set.seed(2025)
ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

## 6) Hyperparameter grid for glmnet
grid <- expand.grid(
  alpha  = c(0, 0.25, 0.5, 0.75, 1),
  lambda = 10^seq(-4, 1, length.out = 30)
)

## 7) Train tuned model with CV
glmnet_cv <- train(
  x = train_x,
  y = train_y,
  method = "glmnet",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = grid,
  family = "binomial",
  standardize = TRUE
)

cat("\n================ Tuned Logistic Regression (glmnet) ================\n")
print(glmnet_cv)
cat("\nBest hyperparameters (alpha, lambda):\n")
print(glmnet_cv$bestTune)

## 8) Predict probabilities: P(target_bin=1) == P(class1)
##    - train_prob here is from the final fitted model on full TRAIN (OK for reporting)
train_prob <- predict(glmnet_cv, newdata = train_x, type = "prob")[, "class1"]
test_prob  <- predict(glmnet_cv, newdata = test_x,  type = "prob")[, "class1"]

## 9) Metrics function: Accuracy, Recall, Precision, Specificity, F1
calc_metrics <- function(y_true01_factor, prob, thr = 0.5) {
  y_true <- as.numeric(as.character(y_true01_factor))  # 0/1
  y_hat  <- ifelse(prob >= thr, 1, 0)
  
  TP <- sum(y_true == 1 & y_hat == 1)
  TN <- sum(y_true == 0 & y_hat == 0)
  FP <- sum(y_true == 0 & y_hat == 1)
  FN <- sum(y_true == 1 & y_hat == 0)
  
  accuracy    <- (TP + TN) / (TP + TN + FP + FN)
  recall      <- ifelse((TP + FN) == 0, NA, TP / (TP + FN))          # Sensitivity
  specificity <- ifelse((TN + FP) == 0, NA, TN / (TN + FP))
  precision   <- ifelse((TP + FP) == 0, NA, TP / (TP + FP))
  f1          <- ifelse(is.na(precision) || is.na(recall) || (precision + recall)==0,
                        NA, 2 * precision * recall / (precision + recall))
  
  cm <- matrix(c(TN, FP, FN, TP), nrow = 2, byrow = TRUE,
               dimnames = list("Actual" = c("0","1"),
                               "Predicted" = c("0","1")))
  
  metrics <- data.frame(
    threshold   = thr,
    accuracy    = accuracy,
    recall      = recall,
    precision   = precision,
    specificity = specificity,
    f1          = f1,
    TP = TP, TN = TN, FP = FP, FN = FN
  )
  
  list(cm = cm, metrics = metrics)
}

report_threshold <- function(y, prob, thr, label="") {
  res <- calc_metrics(y, prob, thr)
  cat("\n----------------", label, "Threshold =", thr, "----------------\n")
  print(res$cm)
  print(res$metrics)
}

## Optional: report common thresholds
report_threshold(train_y01, train_prob, 0.2, "TRAIN (final model)")
report_threshold(train_y01, train_prob, 0.5, "TRAIN (final model)")
report_threshold(test_y01,  test_prob,  0.2, "TEST")
report_threshold(test_y01,  test_prob,  0.5, "TEST")

## 10) Choose best threshold using Youden J from OOF predictions (NO leakage)
##     Use glmnet_cv$pred (out-of-fold) at the BEST alpha/lambda only.
roc_find_best_thr <- function(y_true01_factor, prob) {
  y_num <- as.numeric(as.character(y_true01_factor))
  pred_obj <- prediction(predictions = prob, labels = y_num)
  perf <- performance(pred_obj, "tpr", "fpr")
  
  tpr <- perf@y.values[[1]]
  fpr <- perf@x.values[[1]]
  thr <- perf@alpha.values[[1]]
  
  ok <- !is.na(thr)
  tpr <- tpr[ok]; fpr <- fpr[ok]; thr <- thr[ok]
  
  J <- tpr - fpr
  best_i <- which.max(J)
  
  list(best_threshold = thr[best_i], best_J = J[best_i],
       best_tpr = tpr[best_i], best_fpr = fpr[best_i])
}

## ---- Extract OOF predictions for best tune
best_alpha  <- glmnet_cv$bestTune$alpha
best_lambda <- glmnet_cv$bestTune$lambda

pred_oof <- glmnet_cv$pred %>%
  filter(alpha == best_alpha, lambda == best_lambda) %>%
  arrange(rowIndex)

## Sanity check: should cover all training rows
if (nrow(pred_oof) != nrow(train_x)) {
  cat("\n⚠️ OOF rows:", nrow(pred_oof), " | Train rows:", nrow(train_x), "\n")
  cat("This can happen if some rows were dropped in resampling. Investigate if needed.\n")
}

oof_prob <- pred_oof$class1
oof_y01  <- train_y01[pred_oof$rowIndex]

best_thr_obj <- roc_find_best_thr(oof_y01, oof_prob)
best_thr <- best_thr_obj$best_threshold

cat("\n================ Best threshold from OOF ROC (Youden J) ================\n")
print(best_thr_obj)

## 11) TEST performance using OOF-selected threshold
best_test <- calc_metrics(test_y01, test_prob, best_thr)
cat("\n================ TEST performance using OOF-selected threshold ================\n")
print(best_test$cm)
print(best_test$metrics)

## 12) ROC + AUC (TRAIN/TEST) using ROCR
cat("\n================ ROC/AUC ================\n")

# TRAIN AUC (final model probabilities)
tr_pred <- prediction(train_prob, as.numeric(as.character(train_y01)))
tr_perf <- performance(tr_pred, "tpr", "fpr")
plot(tr_perf, main = "ROC - TRAIN (Tuned Logistic / glmnet) [RAW numeric + OneHot]")
tr_auc <- performance(tr_pred, "auc")@y.values[[1]]
cat("TRAIN AUC:", tr_auc, "\n")

# TEST AUC
ts_pred <- prediction(test_prob, as.numeric(as.character(test_y01)))
ts_perf <- performance(ts_pred, "tpr", "fpr")
plot(ts_perf, main = "ROC - TEST (Tuned Logistic / glmnet) [RAW numeric + OneHot]")
ts_auc <- performance(ts_pred, "auc")@y.values[[1]]
cat("TEST AUC:", ts_auc, "\n")

## 13) Save outputs for reporting
out_df <- data.frame(
  set  = c(rep("train", length(train_prob)), rep("test", length(test_prob))),
  y    = c(as.numeric(as.character(train_y01)), as.numeric(as.character(test_y01))),
  prob = c(train_prob, test_prob)
)
write.csv(out_df, "logistic_glmnet_cv_predictions.csv", row.names = FALSE)
cat("\nSaved: logistic_glmnet_cv_predictions.csv\n")


## ==============================================================
## Decision Tree 2 - Leakage-Free CV + Grid Search (NO Feature Selection)
## Using Phase-1 ENCODED + NORMALIZED data:
##   - train_cleveland_encoded.csv
##   - test_cleveland_encoded.csv
##
## Notes:
##  - Categorical vars already One-Hot Encoded (numeric)
##  - Numeric vars already normalized in the CSV
##  - NO FS: uses ALL predictors
##
## Hyperparameters tuned:
##  - cp, maxdepth, minbucket, split (gini/information)
##
## Threshold:
##  - Selected from OOF probabilities using Youden's J
##
## Outputs:
##  - Best config by OOF-AUC
##  - 5-fold CV metrics (Mean ± SD) @ OOF threshold
##  - Final train/test confusion + AUC + metrics
## ==============================================================

## --------------------------
## 0) Safe package loader
## --------------------------
need_pkg <- function(pkg, must = TRUE) {
  ok <- requireNamespace(pkg, quietly = TRUE)
  if (!ok && must) {
    stop(paste0("Package '", pkg, "' is required but not installed.\n",
                "Install it with: install.packages('", pkg, "')"))
  }
  ok
}

need_pkg("rpart", TRUE)
need_pkg("rpart.plot", TRUE)
need_pkg("ROCR", TRUE)
need_pkg("caret", TRUE)

has_smote <- need_pkg("DMwR2", FALSE) || need_pkg("DMwR", FALSE)

library(rpart)
library(rpart.plot)
library(ROCR)
library(caret)

## --------------------------
## 1) Load Phase-1 encoded data
## --------------------------
train_encoded <- read.csv("train_cleveland_encoded.csv")
test_encoded  <- read.csv("test_cleveland_encoded.csv")

## remove original multi-class target if exists (avoid leakage)
if ("target" %in% colnames(train_encoded)) train_encoded$target <- NULL
if ("target" %in% colnames(test_encoded))  test_encoded$target  <- NULL

## target_bin must exist
stopifnot("target_bin" %in% colnames(train_encoded))
stopifnot("target_bin" %in% colnames(test_encoded))

## Make y labels
train_encoded$y <- factor(train_encoded$target_bin, levels = c(0,1), labels = c("Healthy","Disease"))
test_encoded$y  <- factor(test_encoded$target_bin,  levels = c(0,1), labels = c("Healthy","Disease"))

## drop target_bin
train_encoded$target_bin <- NULL
test_encoded$target_bin  <- NULL

## Ensure same columns (same order)
stopifnot(identical(colnames(train_encoded), colnames(test_encoded)))

trainX <- train_encoded
testX  <- test_encoded

all_vars <- setdiff(colnames(trainX), "y")

## --------------------------
## 2) Helpers
## --------------------------
calc_auc <- function(p, y01){
  as.numeric(ROCR::performance(ROCR::prediction(p, y01), "auc")@y.values[[1]])
}

calc_metrics <- function(y_factor, prob_pos, thr, positive_label="Disease") {
  y01 <- as.integer(y_factor == positive_label)
  pred01 <- as.integer(prob_pos >= thr)
  
  TP <- sum(y01==1 & pred01==1)
  TN <- sum(y01==0 & pred01==0)
  FP <- sum(y01==0 & pred01==1)
  FN <- sum(y01==1 & pred01==0)
  
  acc <- (TP+TN)/(TP+TN+FP+FN)
  prec <- ifelse(TP+FP==0, NA, TP/(TP+FP))
  rec  <- ifelse(TP+FN==0, NA, TP/(TP+FN))
  spec <- ifelse(TN+FP==0, NA, TN/(TN+FP))
  f1   <- ifelse(is.na(prec) | is.na(rec) | (prec+rec)==0, NA, 2*prec*rec/(prec+rec))
  
  c(Accuracy=acc, Precision=prec, Recall=rec, Specificity=spec, F1=f1,
    TP=TP,TN=TN,FP=FP,FN=FN)
}

## Threshold by Youden's J = Recall + Specificity - 1
best_thr_from_oof_youden <- function(y_factor, prob_pos, positive_label="Disease") {
  thresholds <- seq(0.01, 0.99, 0.01)
  
  J_vals <- sapply(thresholds, function(t) {
    met <- calc_metrics(y_factor, prob_pos, t, positive_label = positive_label)
    rec  <- as.numeric(met["Recall"])
    spec <- as.numeric(met["Specificity"])
    if (is.na(rec) || is.na(spec)) return(NA_real_)
    rec + spec - 1
  })
  
  if (all(is.na(J_vals))) return(0.5)
  thresholds[which.max(J_vals)]
}

## --------------------------
## 3) SMOTE (optional) - fold-safe
## --------------------------
smote_fit <- function(df, target_col="y") {
  if (requireNamespace("DMwR2", quietly = TRUE)) {
    form <- as.formula(paste(target_col, "~ ."))
    return(DMwR2::SMOTE(form, df, perc.over = 200, perc.under = 200, k = 5))
  }
  if (requireNamespace("DMwR", quietly = TRUE)) {
    form <- as.formula(paste(target_col, "~ ."))
    return(DMwR::SMOTE(form, df, perc.over = 200, perc.under = 200, k = 5))
  }
  return(df)
}

if (!has_smote) {
  cat("\n[INFO] SMOTE package not found -> running WITHOUT SMOTE.\n",
      "Install DMwR2 for SMOTE: install.packages('DMwR2')\n", sep="")
}

## --------------------------
## 4) Hyperparameter grid
## --------------------------
grid_cp       <- c(0.003, 0.005, 0.01, 0.02)
grid_maxdepth <- c(3, 4, 5)
grid_minbucket<- c(5, 10, 15)
grid_split    <- c("gini", "information")

## --------------------------
## 5) Stratified CV folds
## --------------------------
set.seed(123)
k <- 5
n <- nrow(trainX)
folds <- caret::createFolds(trainX$y, k = k, list = TRUE, returnTrain = FALSE)

## --------------------------
## 6) CV runner (Leakage-Free) -> OOF probs + fold metrics
## --------------------------
run_cv_leakfree <- function(cp, md, mb, split) {
  
  oof_prob <- rep(NA_real_, n)
  fold_metrics <- matrix(NA, nrow=k, ncol=6)
  colnames(fold_metrics) <- c("AUC","Accuracy","Recall","Specificity","Precision","F1")
  
  for (fold in 1:k) {
    va_idx <- folds[[fold]]
    tr_idx <- setdiff(seq_len(n), va_idx)
    
    tr_full <- trainX[tr_idx, , drop=FALSE]
    va_full <- trainX[va_idx, , drop=FALSE]
    
    ## use ALL variables (NO FS)
    tr <- tr_full[, c("y", all_vars), drop=FALSE]
    va <- va_full[, c("y", all_vars), drop=FALSE]
    
    ## SMOTE only on fold train
    tr2 <- smote_fit(tr, "y")
    
    fit <- rpart(
      y ~ .,
      data = tr2,
      method = "class",
      parms = list(split = split),
      control = rpart.control(cp = cp, maxdepth = md, minbucket = mb, xval = 0)
    )
    
    p_va <- predict(fit, newdata = va, type="prob")[, "Disease"]
    oof_prob[va_idx] <- p_va
  }
  
  ## threshold from OOF (Youden J)
  thr <- best_thr_from_oof_youden(trainX$y, oof_prob, positive_label = "Disease")
  
  ## fold metrics (at thr)
  for (fold in 1:k) {
    idx <- folds[[fold]]
    y_fold <- trainX$y[idx]
    p_fold <- oof_prob[idx]
    y01 <- as.integer(y_fold == "Disease")
    
    fold_metrics[fold, "AUC"] <- calc_auc(p_fold, y01)
    met <- calc_metrics(y_fold, p_fold, thr, positive_label = "Disease")
    fold_metrics[fold, "Accuracy"]    <- met["Accuracy"]
    fold_metrics[fold, "Recall"]      <- met["Recall"]
    fold_metrics[fold, "Specificity"] <- met["Specificity"]
    fold_metrics[fold, "Precision"]   <- met["Precision"]
    fold_metrics[fold, "F1"]          <- met["F1"]
  }
  
  y01_all <- as.integer(trainX$y == "Disease")
  auc_oof <- calc_auc(oof_prob, y01_all)
  
  list(
    auc_oof = auc_oof,
    thr = thr,
    oof_prob = oof_prob,
    fold_metrics = as.data.frame(fold_metrics)
  )
}

## --------------------------
## 7) Grid search (best by OOF AUC)
## --------------------------
best <- list(score = -Inf)

cat("\n--- Leakage-Free Grid Search Started (ENCODED+NORMALIZED, NO FS) ---\n")
for (cp in grid_cp)
  for (md in grid_maxdepth)
    for (mb in grid_minbucket)
      for (sp in grid_split) {
        
        res <- run_cv_leakfree(cp, md, mb, sp)
        
        cat("  cp=", cp, " md=", md, " mb=", mb, " split=", sp,
            " | OOF-AUC=", round(res$auc_oof,4),
            " thr=", res$thr, "\n", sep="")
        
        if (!is.na(res$auc_oof) && res$auc_oof > best$score) {
          best$score <- res$auc_oof
          best$cp <- cp
          best$md <- md
          best$mb <- mb
          best$split <- sp
          best$thr <- res$thr
          best$fold_metrics <- res$fold_metrics
        }
      }

cat("\n================ BEST CONFIG (Leakage-Free, NO FS) ================\n")
cat("cp:", best$cp, "| maxdepth:", best$md, "| minbucket:", best$mb, "| split:", best$split, "\n")
cat("OOF AUC:", round(best$score,4), "| OOF threshold(YoudenJ):", best$thr, "\n")

## --------------------------
## 8) CV Summary Mean ± SD
## --------------------------
cv_df <- best$fold_metrics
cat("\n===== 5-Fold CV Summary (Mean ± SD) @ OOF threshold =====\n")
for (m in colnames(cv_df)) {
  cat(m, ": ",
      round(mean(cv_df[[m]], na.rm=TRUE), 4),
      " ± ",
      round(sd(cv_df[[m]], na.rm=TRUE), 4),
      "\n", sep="")
}

## --------------------------
## 9) Final fit on FULL TRAIN + Train/Test evaluation
## --------------------------
train_fs <- trainX[, c("y", all_vars), drop=FALSE]
test_fs  <- testX[,  c("y", all_vars), drop=FALSE]

train_sm <- smote_fit(train_fs, "y")

fit_final <- rpart(
  y ~ .,
  data = train_sm,
  method = "class",
  parms = list(split = best$split),
  control = rpart.control(cp = best$cp, maxdepth = best$md, minbucket = best$mb, xval = 0)
)

prp(fit_final, type=2, extra=104, under=TRUE, faclen=0)

thr <- best$thr

prob_train <- predict(fit_final, newdata = train_fs, type="prob")[, "Disease"]
prob_test  <- predict(fit_final, newdata = test_fs,  type="prob")[, "Disease"]

pred_train <- factor(ifelse(prob_train >= thr, "Disease", "Healthy"), levels=c("Healthy","Disease"))
pred_test  <- factor(ifelse(prob_test  >= thr, "Disease", "Healthy"), levels=c("Healthy","Disease"))

cat("\nConfusion Matrix (TRAIN) @ OOF threshold:\n")
print(table(True=train_fs$y, Pred=pred_train))

cat("\nConfusion Matrix (TEST) @ OOF threshold:\n")
print(table(True=test_fs$y, Pred=pred_test))

y_train01 <- as.integer(train_fs$y == "Disease")
y_test01  <- as.integer(test_fs$y  == "Disease")

auc_train <- calc_auc(prob_train, y_train01)
auc_test  <- calc_auc(prob_test,  y_test01)

cat("\nAUC TRAIN:", round(auc_train,6), "\n")
cat("AUC TEST :", round(auc_test, 6), "\n")

m_train <- calc_metrics(train_fs$y, prob_train, thr, positive_label="Disease")
m_test  <- calc_metrics(test_fs$y,  prob_test,  thr, positive_label="Disease")

cat("\n===== Metrics (TRAIN) @ OOF threshold =====\n")
print(round(m_train, 4))

cat("\n===== Metrics (TEST) @ OOF threshold =====\n")
print(round(m_test, 4))
## --------------------------
## Plot tree (Teacher's 1st method: prp)
## --------------------------
library(rpart.plot)

prp(fit_final)


## ==============================================================
## RF 1 Phase 2 - Tune (mtry, nodesize, maxnodes, ntree) with CV
## Uses Phase 1 outputs: train_cleveland_encoded.csv / test_cleveland_encoded.csv
## Threshold selection: Youden's J (on TRAIN OOF preds only)
## Predictors: USE ORIGINAL COLUMNS (exclude *_norm)
## ==============================================================

library(dplyr)
library(randomForest)
library(pROC)
library(caret)

set.seed(123)

## -----------------------------
## 1) Read Phase 1 encoded data
## -----------------------------
train_encoded <- read.csv("train_cleveland_encoded.csv")
test_encoded  <- read.csv("test_cleveland_encoded.csv")

# remove original multi-class target if exists (avoid leakage)
if ("target" %in% colnames(train_encoded)) train_encoded$target <- NULL
if ("target" %in% colnames(test_encoded))  test_encoded$target  <- NULL

# Create Class as No/Yes
train_encoded$Class <- factor(ifelse(train_encoded$target_bin == 1, "Yes", "No"),
                              levels = c("No","Yes"))
test_encoded$Class  <- factor(ifelse(test_encoded$target_bin == 1, "Yes", "No"),
                              levels = c("No","Yes"))

train_encoded$target_bin <- NULL
test_encoded$target_bin  <- NULL

stopifnot(identical(colnames(train_encoded), colnames(test_encoded)))

## =========================================================
## *** ONLY CHANGE IS HERE: use ORIGINAL columns (drop *_norm)
## =========================================================
# Split X/y
x_cols_all <- setdiff(colnames(train_encoded), "Class")

# drop normalized engineered columns like age_norm, chol_norm, ...
x_cols <- x_cols_all[!grepl("_norm$", x_cols_all)]

X_train <- train_encoded[, x_cols, drop = FALSE]
y_train <- train_encoded$Class

X_test  <- test_encoded[, x_cols, drop = FALSE]
y_test  <- test_encoded$Class

p <- ncol(X_train)  # number of predictors


## -----------------------------
## 2) CV folds
## -----------------------------
K <- 5
folds <- caret::createFolds(y_train, k = K, returnTrain = FALSE)

## -----------------------------
## 3) Define grid for 4 hyperparameters
## -----------------------------
grid <- expand.grid(
  mtry     = unique(pmax(1, c(2, floor(sqrt(p)), floor(p/3), floor(p/2)))),
  nodesize = c(1, 5, 10, 15),
  maxnodes = c(NA, 20, 30, 40),   # NA یعنی محدود نشود
  ntree    = c(200, 500, 800)
)

cat("Grid size =", nrow(grid), "\n")

## -----------------------------
## 4) CV evaluation function (AUC)
## -----------------------------
eval_one_setting <- function(mtry, nodesize, maxnodes, ntree) {
  
  aucs <- numeric(length(folds))
  oof_prob <- rep(NA_real_, length(y_train))
  
  for (i in seq_along(folds)) {
    idx_val <- folds[[i]]
    idx_tr  <- setdiff(seq_len(nrow(X_train)), idx_val)
    
    df_tr  <- data.frame(X_train[idx_tr, , drop = FALSE],  Class = y_train[idx_tr])
    df_val <- data.frame(X_train[idx_val, , drop = FALSE], Class = y_train[idx_val])
    
    if (is.na(maxnodes)) {
      rf <- randomForest(
        x = df_tr[, x_cols, drop = FALSE],
        y = df_tr$Class,
        ntree = ntree,
        mtry = mtry,
        nodesize = nodesize
      )
    } else {
      rf <- randomForest(
        x = df_tr[, x_cols, drop = FALSE],
        y = df_tr$Class,
        ntree = ntree,
        mtry = mtry,
        nodesize = nodesize,
        maxnodes = maxnodes
      )
    }
    
    prob_val <- predict(rf, newdata = df_val[, x_cols, drop = FALSE], type = "prob")[, "Yes"]
    oof_prob[idx_val] <- prob_val
    
    roc_obj <- pROC::roc(df_val$Class, prob_val, levels = c("No","Yes"),
                         direction = "<", quiet = TRUE)
    aucs[i] <- as.numeric(pROC::auc(roc_obj))
  }
  
  list(
    mean_auc = mean(aucs),
    sd_auc   = sd(aucs),
    oof_prob = oof_prob
  )
}

## -----------------------------
## 5) Run grid search
## -----------------------------
results <- vector("list", nrow(grid))

for (g in seq_len(nrow(grid))) {
  params <- grid[g, ]
  out <- eval_one_setting(
    mtry     = params$mtry,
    nodesize = params$nodesize,
    maxnodes = params$maxnodes,
    ntree    = params$ntree
  )
  results[[g]] <- list(
    mtry = params$mtry,
    nodesize = params$nodesize,
    maxnodes = params$maxnodes,
    ntree = params$ntree,
    mean_auc = out$mean_auc,
    sd_auc = out$sd_auc,
    oof_prob = out$oof_prob
  )
  
  if (g %% 10 == 0) cat("Done", g, "of", nrow(grid), "\n")
}

res_df <- do.call(rbind, lapply(results, function(x) {
  data.frame(
    mtry = x$mtry,
    nodesize = x$nodesize,
    maxnodes = x$maxnodes,
    ntree = x$ntree,
    mean_auc = x$mean_auc,
    sd_auc = x$sd_auc
  )
}))

res_df <- res_df %>% arrange(desc(mean_auc))

cat("\nTop 10 settings by CV mean AUC:\n")
print(head(res_df, 10))

best_params <- res_df[1, ]
cat("\n==============================\n")
cat("BEST PARAMS (by CV mean AUC)\n")
cat("==============================\n")
print(best_params)

best_idx <- which.max(res_df$mean_auc)
best_oof_prob <- results[[best_idx]]$oof_prob


## -----------------------------
## 6) Choose threshold on TRAIN using OOF preds (Youden's J)
## -----------------------------
youdenJ_at_thr <- function(thr, y_true, p_yes) {
  y_hat <- factor(ifelse(p_yes >= thr, "Yes", "No"), levels = c("No","Yes"))
  cm <- caret::confusionMatrix(y_hat, y_true, positive = "Yes")
  sens <- as.numeric(cm$byClass["Sensitivity"])
  spec <- as.numeric(cm$byClass["Specificity"])
  sens + spec - 1
}

thr_grid <- seq(0.05, 0.95, by = 0.01)
J_vals <- sapply(thr_grid, youdenJ_at_thr, y_true = y_train, p_yes = best_oof_prob)
best_thr <- thr_grid[which.max(J_vals)]

cat("\n==============================\n")
cat("Best Threshold (TRAIN OOF, Youden's J)\n")
cat("==============================\n")
cat("Threshold =", best_thr, "\n")
cat("Max Youden's J =", max(J_vals, na.rm = TRUE), "\n")


## -----------------------------
## 7) Train final model on FULL TRAIN with best params
## -----------------------------
mp <- best_params$mtry
ns <- best_params$nodesize
mn <- best_params$maxnodes
nt <- best_params$ntree

if (is.na(mn)) {
  rf_final <- randomForest(
    x = X_train,
    y = y_train,
    ntree = nt,
    mtry = mp,
    nodesize = ns
  )
} else {
  rf_final <- randomForest(
    x = X_train,
    y = y_train,
    ntree = nt,
    mtry = mp,
    nodesize = ns,
    maxnodes = mn
  )
}


## -----------------------------
## 8) Evaluate on TRAIN and TEST (using chosen threshold)
## -----------------------------
# TRAIN
p_train <- predict(rf_final, newdata = X_train, type = "prob")[, "Yes"]
roc_train <- pROC::roc(y_train, p_train, levels = c("No","Yes"), direction = "<", quiet = TRUE)
auc_train <- as.numeric(pROC::auc(roc_train))

yhat_train <- factor(ifelse(p_train >= best_thr, "Yes", "No"), levels = c("No","Yes"))
cm_train <- caret::confusionMatrix(yhat_train, y_train, positive = "Yes")

cat("\n==============================\n")
cat("TRAIN performance (FINAL RF)\n")
cat("==============================\n")
cat("AUC =", round(auc_train, 4), "\n")
print(cm_train)

# TEST
p_test <- predict(rf_final, newdata = X_test, type = "prob")[, "Yes"]
roc_test <- pROC::roc(y_test, p_test, levels = c("No","Yes"), direction = "<", quiet = TRUE)
auc_test <- as.numeric(pROC::auc(roc_test))

yhat_test <- factor(ifelse(p_test >= best_thr, "Yes", "No"), levels = c("No","Yes"))
cm_test <- caret::confusionMatrix(yhat_test, y_test, positive = "Yes")

cat("\n==============================\n")
cat("TEST performance (FINAL RF)\n")
cat("==============================\n")
cat("AUC =", round(auc_test, 4), "\n")
print(cm_test)

## ==============================================================
## RF 2 Phase 2 - Tune (mtry, nodesize, maxnodes, ntree) with CV
## Uses Phase 1 outputs: train_cleveland_encoded.csv / test_cleveland_encoded.csv
## Threshold selection: Youden's J (on TRAIN OOF preds only)
## ==============================================================

library(dplyr)
library(randomForest)
library(pROC)
library(caret)

set.seed(123)

## -----------------------------
## 1) Read Phase 1 encoded data
## -----------------------------
train_encoded <- read.csv("train_cleveland_encoded.csv")
test_encoded  <- read.csv("test_cleveland_encoded.csv")

# remove original multi-class target if exists (avoid leakage)
if ("target" %in% colnames(train_encoded)) train_encoded$target <- NULL
if ("target" %in% colnames(test_encoded))  test_encoded$target  <- NULL

# Create Class as No/Yes
train_encoded$Class <- factor(ifelse(train_encoded$target_bin == 1, "Yes", "No"),
                              levels = c("No","Yes"))
test_encoded$Class  <- factor(ifelse(test_encoded$target_bin == 1, "Yes", "No"),
                              levels = c("No","Yes"))

train_encoded$target_bin <- NULL
test_encoded$target_bin  <- NULL

stopifnot(identical(colnames(train_encoded), colnames(test_encoded)))

# Split X/y
x_cols <- setdiff(colnames(train_encoded), "Class")
X_train <- train_encoded[, x_cols, drop = FALSE]
y_train <- train_encoded$Class

X_test  <- test_encoded[, x_cols, drop = FALSE]
y_test  <- test_encoded$Class

p <- ncol(X_train)  # number of predictors


## -----------------------------
## 2) CV folds
## -----------------------------
K <- 5
folds <- caret::createFolds(y_train, k = K, returnTrain = FALSE)

## -----------------------------
## 3) Define grid for 4 hyperparameters
##    (می‌تونی کم/زیادش کنی؛ هرچی بیشتر، زمان بیشتر)
## -----------------------------
grid <- expand.grid(
  mtry     = unique(pmax(1, c(2, floor(sqrt(p)), floor(p/3), floor(p/2)))),
  nodesize = c(1, 5, 10, 15),
  maxnodes = c(NA, 20, 30, 40),   # NA یعنی محدود نشود
  ntree    = c(200, 500, 800)
)

cat("Grid size =", nrow(grid), "\n")

## -----------------------------
## 4) CV evaluation function (AUC)
##    returns mean AUC and also saves CV preds for best-threshold later
## -----------------------------
eval_one_setting <- function(mtry, nodesize, maxnodes, ntree) {
  
  aucs <- numeric(length(folds))
  # store out-of-fold predictions for threshold selection (on TRAIN only)
  oof_prob <- rep(NA_real_, length(y_train))
  
  for (i in seq_along(folds)) {
    idx_val <- folds[[i]]
    idx_tr  <- setdiff(seq_len(nrow(X_train)), idx_val)
    
    df_tr  <- data.frame(X_train[idx_tr, , drop = FALSE],  Class = y_train[idx_tr])
    df_val <- data.frame(X_train[idx_val, , drop = FALSE], Class = y_train[idx_val])
    
    # handle maxnodes NA
    if (is.na(maxnodes)) {
      rf <- randomForest(
        x = df_tr[, x_cols, drop = FALSE],
        y = df_tr$Class,
        ntree = ntree,
        mtry = mtry,
        nodesize = nodesize
      )
    } else {
      rf <- randomForest(
        x = df_tr[, x_cols, drop = FALSE],
        y = df_tr$Class,
        ntree = ntree,
        mtry = mtry,
        nodesize = nodesize,
        maxnodes = maxnodes
      )
    }
    
    prob_val <- predict(rf, newdata = df_val[, x_cols, drop = FALSE], type = "prob")[, "Yes"]
    oof_prob[idx_val] <- prob_val
    
    roc_obj <- pROC::roc(df_val$Class, prob_val, levels = c("No","Yes"),
                         direction = "<", quiet = TRUE)
    aucs[i] <- as.numeric(pROC::auc(roc_obj))
  }
  
  list(
    mean_auc = mean(aucs),
    sd_auc   = sd(aucs),
    oof_prob = oof_prob
  )
}

## -----------------------------
## 5) Run grid search
## -----------------------------
results <- vector("list", nrow(grid))

for (g in seq_len(nrow(grid))) {
  params <- grid[g, ]
  out <- eval_one_setting(
    mtry     = params$mtry,
    nodesize = params$nodesize,
    maxnodes = params$maxnodes,
    ntree    = params$ntree
  )
  results[[g]] <- list(
    mtry = params$mtry,
    nodesize = params$nodesize,
    maxnodes = params$maxnodes,
    ntree = params$ntree,
    mean_auc = out$mean_auc,
    sd_auc = out$sd_auc,
    oof_prob = out$oof_prob
  )
  
  if (g %% 10 == 0) cat("Done", g, "of", nrow(grid), "\n")
}

res_df <- do.call(rbind, lapply(results, function(x) {
  data.frame(
    mtry = x$mtry,
    nodesize = x$nodesize,
    maxnodes = x$maxnodes,
    ntree = x$ntree,
    mean_auc = x$mean_auc,
    sd_auc = x$sd_auc
  )
}))

res_df <- res_df %>% arrange(desc(mean_auc))

cat("\nTop 10 settings by CV mean AUC:\n")
print(head(res_df, 10))

best_params <- res_df[1, ]
cat("\n==============================\n")
cat("BEST PARAMS (by CV mean AUC)\n")
cat("==============================\n")
print(best_params)

# get oof probabilities for the best setting (to choose threshold on TRAIN only)
best_idx <- which.max(res_df$mean_auc)
best_oof_prob <- results[[best_idx]]$oof_prob


## -----------------------------
## 6) Choose threshold on TRAIN using OOF preds (Youden's J)
##    J = Sensitivity + Specificity - 1
## -----------------------------
youdenJ_at_thr <- function(thr, y_true, p_yes) {
  y_hat <- factor(ifelse(p_yes >= thr, "Yes", "No"), levels = c("No","Yes"))
  cm <- caret::confusionMatrix(y_hat, y_true, positive = "Yes")
  sens <- as.numeric(cm$byClass["Sensitivity"])
  spec <- as.numeric(cm$byClass["Specificity"])
  sens + spec - 1
}

thr_grid <- seq(0.05, 0.95, by = 0.01)
J_vals <- sapply(thr_grid, youdenJ_at_thr, y_true = y_train, p_yes = best_oof_prob)
best_thr <- thr_grid[which.max(J_vals)]

cat("\n==============================\n")
cat("Best Threshold (TRAIN OOF, Youden's J)\n")
cat("==============================\n")
cat("Threshold =", best_thr, "\n")
cat("Max Youden's J =", max(J_vals, na.rm = TRUE), "\n")


## -----------------------------
## 7) Train final model on FULL TRAIN with best params
## -----------------------------
mp <- best_params$mtry
ns <- best_params$nodesize
mn <- best_params$maxnodes
nt <- best_params$ntree

if (is.na(mn)) {
  rf_final <- randomForest(
    x = X_train,
    y = y_train,
    ntree = nt,
    mtry = mp,
    nodesize = ns
  )
} else {
  rf_final <- randomForest(
    x = X_train,
    y = y_train,
    ntree = nt,
    mtry = mp,
    nodesize = ns,
    maxnodes = mn
  )
}


## -----------------------------
## 8) Evaluate on TRAIN and TEST (using chosen threshold)
## -----------------------------
# TRAIN
p_train <- predict(rf_final, newdata = X_train, type = "prob")[, "Yes"]
roc_train <- pROC::roc(y_train, p_train, levels = c("No","Yes"), direction = "<", quiet = TRUE)
auc_train <- as.numeric(pROC::auc(roc_train))

yhat_train <- factor(ifelse(p_train >= best_thr, "Yes", "No"), levels = c("No","Yes"))
cm_train <- caret::confusionMatrix(yhat_train, y_train, positive = "Yes")

cat("\n==============================\n")
cat("TRAIN performance (FINAL RF)\n")
cat("==============================\n")
cat("AUC =", round(auc_train, 4), "\n")
print(cm_train)

# TEST
p_test <- predict(rf_final, newdata = X_test, type = "prob")[, "Yes"]
roc_test <- pROC::roc(y_test, p_test, levels = c("No","Yes"), direction = "<", quiet = TRUE)
auc_test <- as.numeric(pROC::auc(roc_test))

yhat_test <- factor(ifelse(p_test >= best_thr, "Yes", "No"), levels = c("No","Yes"))
cm_test <- caret::confusionMatrix(yhat_test, y_test, positive = "Yes")

cat("\n==============================\n")
cat("TEST performance (FINAL RF)\n")
cat("==============================\n")
cat("AUC =", round(auc_test, 4), "\n")
print(cm_test)


## ==============================================================
## FINAL PIPELINE (NEW DATA): SVM-RBF (kernlab) + OOF YoudenJ Threshold + OOF Calibration
## Uses: train_cleveland_encoded.csv / test_cleveland_encoded.csv
## NOTE:
##  - Threshold selection is done on OOF only (NO leakage) using Youden's J.
##  - Calibration is trained on OOF only and evaluated on TEST (analysis only).
## ==============================================================


library(dplyr)
library(caret)
library(pROC)
library(ggplot2)

set.seed(123)

## --------------------------------------------------------------
## 1) Load encoded datasets (NEW preprocessing outputs)
## --------------------------------------------------------------
train_encoded <- read.csv("train_cleveland_encoded.csv", stringsAsFactors = FALSE)
test_encoded  <- read.csv("test_cleveland_encoded.csv",  stringsAsFactors = FALSE)

## --------------------------------------------------------------
## 2) Remove leakage columns FIRST (target multiclass must not be used)
## --------------------------------------------------------------
if ("target" %in% names(train_encoded)) train_encoded$target <- NULL
if ("target" %in% names(test_encoded))  test_encoded$target  <- NULL

## --------------------------------------------------------------
## 3) Sanity checks (AFTER leakage removal)
## --------------------------------------------------------------
stopifnot(!any(duplicated(names(train_encoded))))
stopifnot(!any(duplicated(names(test_encoded))))
stopifnot("target_bin" %in% names(train_encoded))
stopifnot("target_bin" %in% names(test_encoded))
stopifnot(identical(colnames(train_encoded), colnames(test_encoded)))

## --------------------------------------------------------------
## 4) Target prep (binary) + split x/y
## --------------------------------------------------------------
train_encoded$target_bin <- factor(train_encoded$target_bin, levels = c(0, 1))
test_encoded$target_bin  <- factor(test_encoded$target_bin,  levels = c(0, 1))

y_train <- train_encoded$target_bin
y_test  <- test_encoded$target_bin

x_train <- train_encoded %>% select(-target_bin)
x_test  <- test_encoded  %>% select(-target_bin)

## caret needs: neg/pos
y_train2 <- factor(ifelse(y_train == "1", "pos", "neg"), levels = c("neg","pos"))
y_test2  <- factor(ifelse(y_test  == "1", "pos", "neg"), levels = c("neg","pos"))

## Optional: ensure no NA in predictors
stopifnot(sum(is.na(x_train)) == 0)
stopifnot(sum(is.na(x_test))  == 0)

## --------------------------------------------------------------
## 5) Cross-validation plan (store OOF predictions)
## --------------------------------------------------------------
ctrl <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

## --------------------------------------------------------------
## 6) Hyperparameter grid (log-scale)
## --------------------------------------------------------------
grid <- expand.grid(
  sigma = 2 ^ seq(-13, -5, by = 2),
  C     = 2 ^ seq(-1,  7, by = 2)
)

## --------------------------------------------------------------
## 7) Train SVM RBF (kernlab via caret::svmRadial)
## --------------------------------------------------------------
svm_fit <- train(
  x = x_train,
  y = y_train2,
  method = "svmRadial",
  metric = "ROC",
  trControl = ctrl,
  tuneGrid = grid,
  tol = 0.01,
  shrinking = TRUE
)

cat("\n====================\nBest Tune (CV-ROC):\n====================\n")
print(svm_fit$bestTune)

cat("\n====================\nCV Summary:\n====================\n")
print(svm_fit)

## --------------------------------------------------------------
## 8) OOF predictions for bestTune (NO leakage source)
## --------------------------------------------------------------
eps <- 1e-6
oof <- svm_fit$pred %>%
  filter(sigma == svm_fit$bestTune$sigma, C == svm_fit$bestTune$C)

stopifnot(all(c("obs","pos") %in% colnames(oof)))

## --------------------------------------------------------------
## 9) Threshold tuning on OOF ONLY -> maximize Youden's J (NO leakage)
##    J = Sens + Spec - 1  (optimal ROC operating point)
## --------------------------------------------------------------
roc_oof <- pROC::roc(
  response  = oof$obs,
  predictor = oof$pos,
  levels    = c("neg","pos"),
  quiet     = TRUE
)

youden <- pROC::coords(
  roc_oof,
  x = "best",
  best.method = "youden",
  ret = c("threshold","sensitivity","specificity"),
  transpose = FALSE
)

best_t_youden <- as.numeric(youden["threshold"])
best_sens_oof <- as.numeric(youden["sensitivity"])
best_spec_oof <- as.numeric(youden["specificity"])
best_J        <- best_sens_oof + best_spec_oof - 1

cat("\n============================================\n")
cat("Best threshold by OOF-YoudenJ (no leakage):", best_t_youden, "\n")
cat("OOF Sens:", best_sens_oof, " | OOF Spec:", best_spec_oof, "\n")
cat("OOF YoudenJ:", best_J, "\n")
cat("============================================\n")

## --------------------------------------------------------------
## 10) Calibration learned ONLY from OOF (Platt-like logistic on logit(p))
## --------------------------------------------------------------
oof$pos_clipped <- pmin(pmax(oof$pos, eps), 1 - eps)

cal_fit <- glm(
  I(obs == "pos") ~ qlogis(pos_clipped),
  data = oof,
  family = binomial()
)

## --------------------------------------------------------------
## 11) Final evaluation on TEST (single clean evaluation)
## --------------------------------------------------------------
test_prob <- predict(svm_fit, newdata = x_test, type = "prob")[, "pos"]

## ---- Uncalibrated classification with OOF-Youden threshold
test_pred <- factor(ifelse(test_prob >= best_t_youden, "pos", "neg"), levels = c("neg","pos"))
cm <- confusionMatrix(test_pred, y_test2, positive = "pos")

cat("\n============================================\n")
cat("TEST (uncalibrated, OOF-Youden threshold)\n")
cat("============================================\n")
print(cm)

## ROC-AUC on TEST (threshold-free)
roc_test <- pROC::roc(
  response  = y_test2,
  predictor = test_prob,
  levels    = c("neg","pos"),
  quiet     = TRUE
)
cat("\nTest ROC-AUC (uncalibrated):", as.numeric(pROC::auc(roc_test)), "\n")

## --------------------------------------------------------------
## 12) Calibration evaluation on TEST (probability quality only)
## --------------------------------------------------------------
y01 <- ifelse(y_test2 == "pos", 1, 0)

test_prob_clip <- pmin(pmax(test_prob, eps), 1 - eps)
test_prob_cal  <- predict(
  cal_fit,
  newdata = data.frame(pos_clipped = test_prob_clip),
  type = "response"
)

brier_before <- mean((test_prob     - y01)^2)
brier_after  <- mean((test_prob_cal - y01)^2)

cat("\nBrier before (uncalibrated):", brier_before, "\n")
cat("Brier after  (calibrated)  :", brier_after,  "\n")

## --------------------------------------------------------------
## 13) Calibration plot on TEST (display only)
## --------------------------------------------------------------
cal_df <- data.frame(prob = test_prob_cal, y = y01) %>%
  mutate(bin = cut(prob, breaks = seq(0, 1, by = 0.1), include.lowest = TRUE)) %>%
  group_by(bin) %>%
  summarise(
    mean_prob = mean(prob),
    frac_pos  = mean(y),
    n = n(),
    .groups = "drop"
  )

ggplot(cal_df, aes(x = mean_prob, y = frac_pos)) +
  geom_point(size = 2) +
  geom_line() +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(
    title = "Calibration Plot (OOF-trained calibration -> applied to TEST)",
    x = "Mean predicted probability",
    y = "Observed fraction of positives"
  )

## --------------------------------------------------------------
## 14) Final decision (reporting logic)
## --------------------------------------------------------------
cat("\n============================================\n")
cat("FINAL DECISION (classification): use OOF-Youden threshold =", best_t_youden, "\n")
if (brier_after < brier_before) {
  cat("Calibration improved Brier on TEST -> report calibrated probabilities.\n")
} else {
  cat("Calibration did NOT improve Brier on TEST -> use uncalibrated probs for classification;\n")
  cat("report calibration as analysis only.\n")
}
cat("============================================\n")


##=========================
##X_GBOOST
##=========================
rm(list=ls())

library(dplyr)
library(xgboost)
library(pROC)
library(caret)

set.seed(123)

## =========================
## 0) انتخاب نوع دیتاست
## =========================
# TRUE  => train_cleveland_encoded.csv  (نرمال شده + one-hot)
# FALSE => train_cleveland_encoded_raw.csv (خام + one-hot)
use_normalized <- TRUE

train_path <- if (use_normalized) "train_cleveland_encoded.csv" else "train_cleveland_encoded_raw.csv"
test_path  <- if (use_normalized) "test_cleveland_encoded.csv"  else "test_cleveland_encoded_raw.csv"

## =========================
## 1) Load
## =========================
train_df <- read.csv(train_path, stringsAsFactors = FALSE)
test_df  <- read.csv(test_path,  stringsAsFactors = FALSE)

# حذف ستون لیکیج target اگر وجود دارد
if ("target" %in% names(train_df)) train_df$target <- NULL
if ("target" %in% names(test_df))  test_df$target  <- NULL

stopifnot("target_bin" %in% names(train_df))
stopifnot("target_bin" %in% names(test_df))
stopifnot(identical(names(train_df), names(test_df)))

# y (0/1) مطمئن
y_train <- as.numeric(as.character(train_df$target_bin))
y_test  <- as.numeric(as.character(test_df$target_bin))
stopifnot(all(y_train %in% c(0,1)))
stopifnot(all(y_test  %in% c(0,1)))

# X matrix
X_train <- train_df %>% select(-target_bin) %>% data.matrix()
X_test  <- test_df  %>% select(-target_bin) %>% data.matrix()

dtrain_all <- xgb.DMatrix(X_train, label = y_train)
dtest      <- xgb.DMatrix(X_test,  label = y_test)

cat("Loaded:", if(use_normalized) "NORMALIZED" else "RAW+ONEHOT", "\n")
cat("Train:", nrow(X_train), " Test:", nrow(X_test), " Features:", ncol(X_train), "\n\n")

## =========================
## 2) Params (baseline قوی و پایدار)
## =========================
pos <- sum(y_train == 1); neg <- sum(y_train == 0)
scale_pos_weight <- ifelse(pos == 0, 1, neg/pos)

params <- list(
  booster = "gbtree",
  objective = "binary:logistic",
  eval_metric = "auc",
  eta = 0.05,
  max_depth = 4,
  min_child_weight = 1,
  subsample = 0.85,
  colsample_bytree = 0.85,
  gamma = 0,
  lambda = 1,
  alpha = 0,
  scale_pos_weight = scale_pos_weight
)

## =========================
## 3) فقط برای best_nrounds: CV (سریع)
## =========================
set.seed(123)
cv <- xgb.cv(
  params = params,
  data = dtrain_all,
  nrounds = 2000,
  nfold = 5,
  stratified = TRUE,
  early_stopping_rounds = 30,
  verbose = 0
)

best_nrounds <- cv$best_iteration
if (is.null(best_nrounds) || length(best_nrounds) == 0) {
  elog <- cv$evaluation_log
  auc_candidates <- c("test_auc_mean","test-auc-mean","test_auc","test-auc")
  auc_col <- auc_candidates[auc_candidates %in% names(elog)][1]
  if (is.na(auc_col)) stop("Cannot find CV test AUC column in evaluation_log")
  best_nrounds <- which.max(elog[[auc_col]])
}
cat("Best nrounds:", best_nrounds, "\n\n")

## =========================
## 4) OOF predictions (همان ساختار SVM شما)
## =========================
set.seed(123)
folds <- caret::createFolds(factor(y_train, levels = c(0,1)), k = 5, list = TRUE)

p_oof <- rep(NA_real_, length(y_train))

for (k in seq_along(folds)) {
  val_idx <- folds[[k]]
  tr_idx  <- setdiff(seq_along(y_train), val_idx)
  
  dtr  <- xgb.DMatrix(X_train[tr_idx, , drop=FALSE], label = y_train[tr_idx])
  dval <- xgb.DMatrix(X_train[val_idx, , drop=FALSE], label = y_train[val_idx])
  
  m <- xgb.train(params = params, data = dtr, nrounds = best_nrounds, verbose = 0)
  p_oof[val_idx] <- predict(m, dval)
}
stopifnot(!any(is.na(p_oof)))

## =========================
## 5) Threshold = Youden’s J روی OOF (بدون لیکیج)
## =========================
roc_oof <- pROC::roc(response = y_train, predictor = p_oof, quiet = TRUE)
youden <- pROC::coords(
  roc_oof,
  x = "best",
  best.method = "youden",
  ret = c("threshold","sensitivity","specificity"),
  transpose = FALSE
)

thr_youden <- as.numeric(youden["threshold"])
cat("OOF-Youden threshold:", round(thr_youden, 4),
    "| OOF Sens:", round(as.numeric(youden["sensitivity"]), 4),
    "| OOF Spec:", round(as.numeric(youden["specificity"]), 4), "\n\n")

## =========================
## 6) Train FINAL model on ALL TRAIN
## =========================
final_xgb <- xgb.train(params = params, data = dtrain_all, nrounds = best_nrounds, verbose = 0)

## =========================
## 7) Evaluate on TEST با همان threshold (قابل مقایسه با مدل‌های دیگر)
## =========================
p_test <- predict(final_xgb, dtest)

roc_test <- pROC::roc(response = y_test, predictor = p_test, quiet = TRUE)
auc_test <- as.numeric(pROC::auc(roc_test))
cat("TEST ROC-AUC:", round(auc_test, 4), "\n")

pred_youden <- ifelse(p_test >= thr_youden, 1, 0)
cm_youden <- caret::confusionMatrix(
  factor(pred_youden, levels = c(0,1)),
  factor(y_test,      levels = c(0,1)),
  positive = "1"
)

cat("\nConfusion Matrix @OOF-Youden:\n")
print(cm_youden)

## (اختیاری) مرجع 0.50
pred_05 <- ifelse(p_test >= 0.5, 1, 0)

## =========================
## 8) Save outputs
## =========================
out <- data.frame(
  y_true = y_test,
  p_hat  = p_test,
  pred_05 = pred_05,
  pred_oof_youden = pred_youden,
  thr_oof_youden  = thr_youden
)

write.csv(out, "xgb_test_predictions_OOF_youden.csv", row.names = FALSE)
xgb.save(final_xgb, "final_xgb_model.json")
saveRDS(
  list(
    dataset_used = if(use_normalized) "train_cleveland_encoded.csv" else "train_cleveland_encoded_raw.csv",
    params = params,
    best_nrounds = best_nrounds,
    thr_oof_youden = thr_youden
  ),
  "xgb_training_recipe.rds"
)

cat("\nSaved:\n- xgb_test_predictions_OOF_youden.csv\n- final_xgb_model.json\n- xgb_training_recipe.rds\n")



## ==============================================================
## LEAKAGE-FREE STACKING (5 base models) + META = RandomForest
## Base models:
##   1) Logistic (glmnet)
##   2) RandomForest
##   3) DecisionTree (rpart)
##   4) SVM-RBF (caret::svmRadial)
##   5) XGBoost
##
## Data:
##   train_cleveland_encoded.csv / test_cleveland_encoded.csv
##
## Key:
##   - Base OOF probabilities are generated with ONE shared outer CV split
##   - Meta threshold is chosen using META-OOF (not in-sample)
## ==============================================================

rm(list=ls())

## ---------------------------
## 0) Packages
## ---------------------------
need_pkg <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop("Package '", pkg, "' is required. Install with: install.packages('", pkg, "')")
  }
}

need_pkg("dplyr")
need_pkg("caret")
need_pkg("pROC")
need_pkg("glmnet")
need_pkg("randomForest")
need_pkg("rpart")
need_pkg("kernlab")
need_pkg("xgboost")

library(dplyr)
library(caret)
library(pROC)
library(glmnet)
library(randomForest)
library(rpart)
library(kernlab)
library(xgboost)

set.seed(123)

## ---------------------------
## 1) Load data (ENCODED)
## ---------------------------
train_df <- read.csv("train_cleveland_encoded.csv", stringsAsFactors = FALSE)
test_df  <- read.csv("test_cleveland_encoded.csv",  stringsAsFactors = FALSE)

## remove leakage column if exists
if ("target" %in% names(train_df)) train_df$target <- NULL
if ("target" %in% names(test_df))  test_df$target  <- NULL

stopifnot("target_bin" %in% names(train_df))
stopifnot("target_bin" %in% names(test_df))
stopifnot(identical(names(train_df), names(test_df)))

y_train01 <- as.integer(as.character(train_df$target_bin))
y_test01  <- as.integer(as.character(test_df$target_bin))

x_train <- train_df %>% select(-target_bin)
x_test  <- test_df  %>% select(-target_bin)

## caret-friendly labels for some models
y_train_caret <- factor(ifelse(y_train01==1, "pos", "neg"), levels=c("neg","pos"))
y_test_caret  <- factor(ifelse(y_test01==1,  "pos", "neg"), levels=c("neg","pos"))

## ---------------------------
## 2) Helpers
## ---------------------------
youden_from_probs <- function(y01, prob) {
  roc_obj <- pROC::roc(response = y01, predictor = prob, quiet = TRUE, direction = "<")
  co <- pROC::coords(
    roc_obj, x="best", best.method="youden",
    ret=c("threshold","sensitivity","specificity"), transpose = FALSE
  )
  thr <- as.numeric(co["threshold"])
  sens <- as.numeric(co["sensitivity"])
  spec <- as.numeric(co["specificity"])
  list(threshold=thr, sens=sens, spec=spec, youdenJ = sens + spec - 1)
}

calc_metrics <- function(y01, prob, thr) {
  pred01 <- ifelse(prob >= thr, 1, 0)
  TP <- sum(y01==1 & pred01==1)
  TN <- sum(y01==0 & pred01==0)
  FP <- sum(y01==0 & pred01==1)
  FN <- sum(y01==1 & pred01==0)
  
  acc  <- (TP+TN)/(TP+TN+FP+FN)
  rec  <- ifelse((TP+FN)==0, NA, TP/(TP+FN))
  spec <- ifelse((TN+FP)==0, NA, TN/(TN+FP))
  prec <- ifelse((TP+FP)==0, NA, TP/(TP+FP))
  f1   <- ifelse(is.na(prec) || is.na(rec) || (prec+rec)==0, NA, 2*prec*rec/(prec+rec))
  
  list(
    cm = matrix(c(TN,FP,FN,TP), nrow=2, byrow=TRUE,
                dimnames=list(Actual=c("0","1"), Pred=c("0","1"))),
    metrics = data.frame(Accuracy=acc, Precision=prec, Recall=rec, Specificity=spec, F1=f1,
                         TP=TP,TN=TN,FP=FP,FN=FN)
  )
}

auc01 <- function(y01, prob) {
  as.numeric(pROC::auc(pROC::roc(y01, prob, quiet=TRUE, direction="<")))
}

## ---- FIX: robust best_nrounds getter (handles NULL best_iteration)
get_best_nrounds <- function(cv_obj) {
  if (!is.null(cv_obj$best_iteration) && length(cv_obj$best_iteration) == 1) {
    return(as.integer(cv_obj$best_iteration))
  }
  elog <- cv_obj$evaluation_log
  auc_candidates <- c("test_auc_mean","test-auc-mean","test_auc","test-auc")
  auc_col <- auc_candidates[auc_candidates %in% names(elog)][1]
  if (is.na(auc_col)) {
    stop("Cannot find a TEST AUC column in xgb.cv evaluation_log. Available columns: ",
         paste(names(elog), collapse = ", "))
  }
  best_idx <- which.max(elog[[auc_col]])
  if (length(best_idx) == 0 || is.na(best_idx)) {
    stop("Could not determine best nrounds from evaluation_log.")
  }
  as.integer(best_idx)
}

## ---------------------------
## 3) Outer CV folds (shared) for OOF base predictions
## ---------------------------
K <- 5
folds_outer <- caret::createFolds(y_train_caret, k = K, returnTrain = FALSE)

n <- nrow(x_train)
oof_lr  <- rep(NA_real_, n)
oof_rf  <- rep(NA_real_, n)
oof_dt  <- rep(NA_real_, n)
oof_svm <- rep(NA_real_, n)
oof_xgb <- rep(NA_real_, n)

## ---------------------------
## 4) Base models: train on fold-train, predict on fold-val (OOF)
## ---------------------------
for (k in seq_along(folds_outer)) {
  idx_val <- folds_outer[[k]]
  idx_tr  <- setdiff(seq_len(n), idx_val)
  
  Xtr <- x_train[idx_tr, , drop=FALSE]
  Xva <- x_train[idx_val, , drop=FALSE]
  ytr01 <- y_train01[idx_tr]
  yva01 <- y_train01[idx_val]
  
  ytr_caret <- factor(ifelse(ytr01==1,"pos","neg"), levels=c("neg","pos"))
  
  ## ---- (1) Logistic glmnet inside fold
  xmat_tr <- as.matrix(data.matrix(Xtr))
  xmat_va <- as.matrix(data.matrix(Xva))
  
  cv_glm <- cv.glmnet(
    x = xmat_tr, y = ytr01,
    family="binomial", alpha=1,
    nfolds=5, type.measure="auc",
    standardize = FALSE
  )
  prob_lr <- as.numeric(predict(cv_glm, newx=xmat_va, s="lambda.1se", type="response"))
  oof_lr[idx_val] <- prob_lr
  
  ## ---- (2) RandomForest base
  rf_fit <- randomForest(
    x = Xtr, y = ytr_caret,
    ntree = 500,
    mtry = max(1, floor(sqrt(ncol(Xtr)))),
    nodesize = 5
  )
  oof_rf[idx_val] <- predict(rf_fit, newdata = Xva, type = "prob")[,"pos"]
  
  ## ---- (3) DecisionTree base
  dt_fit <- rpart(
    ytr_caret ~ .,
    data = data.frame(Xtr, ytr_caret = ytr_caret),
    method = "class",
    control = rpart.control(cp=0.01, maxdepth=5, minbucket=10, xval=0)
  )
  oof_dt[idx_val] <- predict(dt_fit, newdata = data.frame(Xva), type="prob")[,"pos"]
  
  ## ---- (4) SVM-RBF base (small tuning)
  ctrl_inner <- trainControl(
    method="cv", number=3,
    classProbs=TRUE, summaryFunction=twoClassSummary
  )
  svm_fit <- train(
    x = Xtr, y = ytr_caret,
    method = "svmRadial",
    metric = "ROC",
    trControl = ctrl_inner,
    tuneLength = 5
  )
  oof_svm[idx_val] <- predict(svm_fit, newdata = Xva, type="prob")[,"pos"]
  
  ## ---- (5) XGBoost base (FIXED best_nrounds)
  dtr <- xgb.DMatrix(data.matrix(Xtr), label = ytr01)
  dva <- xgb.DMatrix(data.matrix(Xva), label = yva01)
  
  pos <- sum(ytr01==1); neg <- sum(ytr01==0)
  spw <- ifelse(pos==0, 1, neg/pos)
  
  params <- list(
    booster="gbtree",
    objective="binary:logistic",
    eval_metric="auc",
    eta=0.05, max_depth=4,
    min_child_weight=1,
    subsample=0.85, colsample_bytree=0.85,
    gamma=0, lambda=1, alpha=0,
    scale_pos_weight = spw
  )
  
  cvx <- xgb.cv(
    params=params, data=dtr,
    nrounds=800, nfold=3, stratified=TRUE,
    early_stopping_rounds=25, verbose=0
  )
  best_nrounds <- get_best_nrounds(cvx)
  
  xgb_fit <- xgb.train(params=params, data=dtr, nrounds=best_nrounds, verbose=0)
  oof_xgb[idx_val] <- predict(xgb_fit, dva)
  
  cat("Fold", k, "done.\n")
}

stopifnot(!any(is.na(oof_lr)),
          !any(is.na(oof_rf)),
          !any(is.na(oof_dt)),
          !any(is.na(oof_svm)),
          !any(is.na(oof_xgb)))

base_oof <- data.frame(
  y = y_train_caret,
  lr  = oof_lr,
  rf  = oof_rf,
  dt  = oof_dt,
  svm = oof_svm,
  xgb = oof_xgb
)

cat("\n[OK] Base OOF matrix ready:", nrow(base_oof), "rows\n")

## ---------------------------
## 5) META-OOF for threshold selection (no leakage)
## ---------------------------
folds_meta <- caret::createFolds(base_oof$y, k = 5, returnTrain = FALSE)
meta_oof_prob <- rep(NA_real_, nrow(base_oof))

for (k in seq_along(folds_meta)) {
  idx_val <- folds_meta[[k]]
  idx_tr  <- setdiff(seq_len(nrow(base_oof)), idx_val)
  
  meta_tr <- base_oof[idx_tr, , drop=FALSE]
  meta_va <- base_oof[idx_val, , drop=FALSE]
  
  meta_rf <- randomForest(
    x = meta_tr[, c("lr","rf","dt","svm","xgb")],
    y = meta_tr$y,
    ntree = 1000,
    mtry = 2,
    nodesize = 3
  )
  meta_oof_prob[idx_val] <- predict(meta_rf, newdata = meta_va[, c("lr","rf","dt","svm","xgb")],
                                    type="prob")[,"pos"]
}

stopifnot(!any(is.na(meta_oof_prob)))

thr_meta <- youden_from_probs(y_train01, meta_oof_prob)
thr_stack <- thr_meta$threshold

cat("\n================ META (RF) threshold from META-OOF ================\n")
print(data.frame(
  Threshold = thr_stack,
  YoudenJ   = thr_meta$youdenJ,
  Sens      = thr_meta$sens,
  Spec      = thr_meta$spec
))

## ---------------------------
## 6) Fit FINAL meta-model RF on ALL base_oof
## ---------------------------
meta_fit <- randomForest(
  x = base_oof[, c("lr","rf","dt","svm","xgb")],
  y = base_oof$y,
  ntree = 1500,
  mtry = 2,
  nodesize = 3,
  importance = TRUE
)

cat("\n[INFO] Meta RF variable importance:\n")
print(importance(meta_fit))

## ---------------------------
## 7) Train base models on FULL TRAIN and predict TEST
## ---------------------------

## (1) Logistic glmnet full
cv_glm_full <- cv.glmnet(
  x = as.matrix(data.matrix(x_train)),
  y = y_train01,
  family="binomial", alpha=1,
  nfolds=5, type.measure="auc",
  standardize=FALSE
)
p_lr_test <- as.numeric(predict(cv_glm_full, newx=as.matrix(data.matrix(x_test)),
                                s="lambda.1se", type="response"))

## (2) RF full
rf_full <- randomForest(
  x=x_train, y=y_train_caret,
  ntree=500,
  mtry=max(1, floor(sqrt(ncol(x_train)))),
  nodesize=5
)
p_rf_test <- predict(rf_full, newdata=x_test, type="prob")[,"pos"]

## (3) DT full
dt_full <- rpart(
  y_train_caret ~ .,
  data = data.frame(x_train, y_train_caret=y_train_caret),
  method="class",
  control=rpart.control(cp=0.01, maxdepth=5, minbucket=10, xval=0)
)
p_dt_test <- predict(dt_full, newdata=data.frame(x_test), type="prob")[,"pos"]

## (4) SVM full
ctrl_inner_full <- trainControl(method="cv", number=5, classProbs=TRUE, summaryFunction=twoClassSummary)
svm_full <- train(
  x=x_train, y=y_train_caret,
  method="svmRadial",
  metric="ROC",
  trControl=ctrl_inner_full,
  tuneLength=7
)
p_svm_test <- predict(svm_full, newdata=x_test, type="prob")[,"pos"]

## (5) XGB full (FIXED best_nrounds)
pos <- sum(y_train01==1); neg <- sum(y_train01==0)
spw <- ifelse(pos==0, 1, neg/pos)

params_full <- list(
  booster="gbtree",
  objective="binary:logistic",
  eval_metric="auc",
  eta=0.05, max_depth=4,
  min_child_weight=1,
  subsample=0.85, colsample_bytree=0.85,
  gamma=0, lambda=1, alpha=0,
  scale_pos_weight = spw
)

dtrain_all <- xgb.DMatrix(data.matrix(x_train), label=y_train01)
dtest      <- xgb.DMatrix(data.matrix(x_test),  label=y_test01)

cvx_full <- xgb.cv(
  params=params_full, data=dtrain_all,
  nrounds=2000, nfold=5, stratified=TRUE,
  early_stopping_rounds=30, verbose=0
)
best_nrounds_full <- get_best_nrounds(cvx_full)

xgb_full <- xgb.train(params=params_full, data=dtrain_all, nrounds=best_nrounds_full, verbose=0)
p_xgb_test <- predict(xgb_full, dtest)

base_test <- data.frame(
  lr=p_lr_test, rf=p_rf_test, dt=p_dt_test, svm=p_svm_test, xgb=p_xgb_test
)

## ---------------------------
## 8) META prediction on TEST
## ---------------------------
p_stack_test <- predict(meta_fit, newdata=base_test, type="prob")[,"pos"]

## ---------------------------
## 9) Evaluate (TEST) for each base model using its own OOF-Youden threshold
##     and stacking using meta-OOF threshold
## ---------------------------
thr_lr  <- youden_from_probs(y_train01, oof_lr)
thr_rf  <- youden_from_probs(y_train01, oof_rf)
thr_dt  <- youden_from_probs(y_train01, oof_dt)
thr_svm <- youden_from_probs(y_train01, oof_svm)
thr_xgb <- youden_from_probs(y_train01, oof_xgb)

eval_one <- function(name, prob_test, thr_obj) {
  thr <- thr_obj$threshold
  data.frame(
    Model=name,
    Threshold=thr,
    AUC=auc01(y_test01, prob_test),
    t(calc_metrics(y_test01, prob_test, thr)$metrics[1, c("Accuracy","Precision","Recall","Specificity","F1")])
  )
}

results_test <- bind_rows(
  eval_one("SVM-RBF", p_svm_test, thr_svm),
  eval_one("Logistic(glmnet)", p_lr_test, thr_lr),
  eval_one("DecisionTree(rpart)", p_dt_test, thr_dt),
  eval_one("RandomForest", p_rf_test, thr_rf),
  eval_one("XGBoost", p_xgb_test, thr_xgb),
  eval_one("STACKING(meta=RF)", p_stack_test, list(threshold=thr_stack))
) %>% arrange(desc(AUC))

cat("\n==================== TEST METRICS (fair thresholds) ====================\n")
print(results_test)

## ---------------------------
## 10) Console outputs
## ---------------------------
cat("\n\n============================\n")
cat("STACKING OUTPUTS (CONSOLE)\n")
cat("============================\n")

cat("\n[1] Base OOF predictions on TRAIN:\n")
print(head(base_oof, 10))

thr_table <- data.frame(
  Model = c("Logistic", "RandomForest", "DecisionTree", "SVM", "XGBoost", "STACKING(meta=RF)"),
  Threshold = c(thr_lr$threshold, thr_rf$threshold, thr_dt$threshold, thr_svm$threshold, thr_xgb$threshold, thr_stack),
  YoudenJ   = c(thr_lr$youdenJ,   thr_rf$youdenJ,   thr_dt$youdenJ,   thr_svm$youdenJ,   thr_xgb$youdenJ,   thr_meta$youdenJ),
  Sens      = c(thr_lr$sens,      thr_rf$sens,      thr_dt$sens,      thr_svm$sens,      thr_xgb$sens,      thr_meta$sens),
  Spec      = c(thr_lr$spec,      thr_rf$spec,      thr_dt$spec,      thr_svm$spec,      thr_xgb$spec,      thr_meta$spec)
)
cat("\n[2] Thresholds from OOF (base + meta):\n")
print(thr_table)

test_probs <- data.frame(
  y_true  = y_test01,
  p_lr    = p_lr_test,
  p_rf    = p_rf_test,
  p_dt    = p_dt_test,
  p_svm   = p_svm_test,
  p_xgb   = p_xgb_test,
  p_stack = p_stack_test
)
cat("\n[3] Test probabilities (base + stacking):\n")
print(head(test_probs, 10))

cat("\n[4] TEST metrics comparison:\n")
print(results_test)

cat("\n============================\n")
cat("END OF STACKING OUTPUTS\n")
cat("============================\n\n")

## ---------------------------
## 11) Optional save (commented)
## ---------------------------
# write.csv(base_oof, "stacking_base_oof_predictions_train.csv", row.names=FALSE)
# write.csv(test_probs, "stacking_test_probabilities.csv", row.names=FALSE)
# write.csv(thr_table, "stacking_thresholds_from_oof.csv", row.names=FALSE)
# write.csv(results_test, "stacking_test_metrics_comparison.csv", row.names=FALSE)

cat("\n\n============================\n")
cat("STACKING OUTPUTS (CONSOLE)\n")
cat("============================\n")

## -------------------------------------------------
## [1] Base OOF predictions on TRAIN
## -------------------------------------------------
cat("\n[1] Base OOF predictions on TRAIN:\n")
cat("Dimensions:", nrow(base_oof), "rows x", ncol(base_oof), "cols\n")
print(head(base_oof, 10))

## -------------------------------------------------
## [2] Thresholds from OOF (base models + meta)
## -------------------------------------------------
thr_table <- data.frame(
  Model = c("Logistic", "RandomForest", "DecisionTree", "SVM", "XGBoost", "STACKING(meta=RF)"),
  Threshold = c(
    thr_lr$threshold,
    thr_rf$threshold,
    thr_dt$threshold,
    thr_svm$threshold,
    thr_xgb$threshold,
    thr_stack
  ),
  YoudenJ = c(
    thr_lr$youdenJ,
    thr_rf$youdenJ,
    thr_dt$youdenJ,
    thr_svm$youdenJ,
    thr_xgb$youdenJ,
    thr_meta$youdenJ
  ),
  Sens = c(
    thr_lr$sens,
    thr_rf$sens,
    thr_dt$sens,
    thr_svm$sens,
    thr_xgb$sens,
    thr_meta$sens
  ),
  Spec = c(
    thr_lr$spec,
    thr_rf$spec,
    thr_dt$spec,
    thr_svm$spec,
    thr_xgb$spec,
    thr_meta$spec
  )
)

cat("\n[2] Thresholds from OOF (base + meta):\n")
print(thr_table)

## -------------------------------------------------
## [3] Test probabilities (base + stacking)
## -------------------------------------------------
test_probs <- data.frame(
  y_true  = y_test01,
  p_lr    = p_lr_test,
  p_rf    = p_rf_test,
  p_dt    = p_dt_test,
  p_svm   = p_svm_test,
  p_xgb   = p_xgb_test,
  p_stack = p_stack_test
)

cat("\n[3] Test probabilities (base + stacking):\n")
cat("Dimensions:", nrow(test_probs), "rows x", ncol(test_probs), "cols\n")
print(head(test_probs, 10))

## -------------------------------------------------
## [4] TEST metrics comparison table
## -------------------------------------------------
cat("\n[4] TEST metrics comparison (OOF-Youden thresholds):\n")
print(results_test)

cat("\n============================\n")
cat("END OF STACKING OUTPUTS\n")
cat("============================\n\n")