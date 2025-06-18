
library(lme4)      
library(lmerTest)  
library(ggplot2)   
library(ggeffects) 
library(dplyr)     

# -------------------------------
#DATASET
# -------------------------------
data <- read.csv("dataset_CoLAGaze.csv")  
# variables to factors 
data$label <- factor(data$label)              # 'label' indicates Grammatical vs. Ungrammatical
data$pair  <- factor(data$pair)                # 'pair' identifies each sentence pair
data$session_label <- factor(data$session_label)  # 'session_label' identifies each participant

# set contrasts to sum contrasts 
data$label <- factor(data$label, levels = c("1", "0"))
#contrasts(data$label) <- contr.sum(nlevels(data$label))
contrasts(data$label) <- 0.5 * contr.sum(nlevels(data$label))




###Log transform the features (to meet the distribution normality assumption)

data$log_reading_durations <- log(data$reading_durations) # ln(x)
data$log_rereading_time <- log1p(data$rereading_time) # since rereading time can be 0, ln(1+x) is used
data$log_total_fixation <- log(data$total_fixation_duration_mean) # ln(x)



library(ggplot2)
library(dplyr)
library(tidyr)


# Create a long-format dataframe for plotting
log_data <- dplyr::select(data, log_reading_durations, log_rereading_time, log_total_fixation) %>%
  pivot_longer(cols = everything(), names_to = "Measure", values_to = "Value")


# Plot density curves
ggplot(log_data, aes(x = Value)) +
  geom_density(fill = "steelblue", alpha = 0.5) +
  facet_wrap(~ Measure, scales = "free", ncol = 1) +
  theme_minimal() +
  labs(
    title = "Density Plots of Log-Transformed Eye-Tracking Measures",
    x = "Log-Transformed Value",
    y = "Density"
  )

# -------------------------------
# mixed-effects models for each measure
# -------------------------------
# Reading duration 
m <- lmer(log_reading_durations ~ label + (1 + label | pair) + (1 + label | session_label), data = data)
summary(m) 
#plot(m)  # Residuals vs. fitted, Q-Q plot, etc.


# Rereading time model
#m_2 <- lmer(log_rereading_time ~ label + (1 + label | pair) + (1 + label | session_label), data = data)
#summary(m_2)
#plot(m_2)

# Total fixation duration model
m_3 <- lmer(log_total_fixation ~ label + (1 + label | pair) + (1 + label | session_label), data = data)
summary(m_3)
#plot(m_3)

# Number of regressions (with Poisson GLMM with an offset for sentence length)
m_regressions <- glmer(
  numbers_of_regressions_count ~ label + (1 + label | pair) + (1 + label | session_label) + offset(log(sentence_length)),
  data = data, family = poisson(link = "log")
)
summary(m_regressions)
#plot(m_regressions)

# Number of backtracks (Poisson GLMM with offset)
m_backtracks <- glmer(
  numbers_of_backtracks_count ~ label + (1 + label | pair) + (1 + label | session_label) + offset(log(sentence_length)),
  data = data, family = poisson(link = "log")
)
summary(m_backtracks)
#plot(m_regressions)

# fixation count model (Poisson GLMM with offset)
m_fixcount <- glmer(
  normalized_fix_count_raw ~ label + (1 + label | pair) + (1 + label | session_label) + offset(log(sentence_length)),
  data = data, family = poisson(link = "log")
)
summary(m_fixcount)
#plot(m_regressions)

# -------------------------------
# function to extract the predictions and SEs from the models
# -------------------------------
# extracts the fixed effect estimates from a model and computes the predicted values for the two conditions (gram and ungram) using sum contrasts.


extract_predictions <- function(model, measure_name) {
  # extract fixed effects estimates and their SEs
  fixed_effects <- coef(summary(model))
  intercept <- fixed_effects["(Intercept)", "Estimate"]  # grand mean
  label_effect <- fixed_effects["label1", "Estimate"]      # label effect
  
  # variance-covariance matrix for the fixed effects (to be used in computing SEs)
  vcov_mat <- vcov(model)
  
  # for the gram condition, the prediction is (Intercept + label effect).
  # Var(Intercept + label_effect) = Var(Intercept) + Var(label_effect) + 2 * Cov(Intercept, label_effect)
  var_grammatical <- vcov_mat["(Intercept)", "(Intercept)"] +
    vcov_mat["label1", "label1"] +
    2 * vcov_mat["(Intercept)", "label1"]
  SE_grammatical <- sqrt(var_grammatical)
  
  # for the ungram condition, the prediction is (Intercept - label effect).
  # Var(Intercept - label_effect) = Var(Intercept) + Var(label_effect) - 2 * Cov(Intercept, label_effect)
  var_ungrammatical <- vcov_mat["(Intercept)", "(Intercept)"] +
    vcov_mat["label1", "label1"] -
    2 * vcov_mat["(Intercept)", "label1"]
  SE_ungrammatical <- sqrt(var_ungrammatical)
  
  #  predicted values for each condition
  predictions <- c(
    Grammatical = intercept + label_effect,
    Ungrammatical = intercept - label_effect
  )
  
  # standard errors combined into a vector
  ses <- c(
    Grammatical = SE_grammatical,
    Ungrammatical = SE_ungrammatical
  )
  
  # combine into dataframe
  data.frame(
    label = names(predictions),
    predicted = predictions,
    SE = ses,
    measure = measure_name
  )
}

# -------------------------------
# get the predictions for each of the models
# -------------------------------
pred_m      <- extract_predictions(m, "Reading duration")
#pred_m_2    <- extract_predictions(m_2, "Rereading time")
pred_m_3    <- extract_predictions(m_3, "Total fixation duration")
pred_m_reg  <- extract_predictions(m_regressions, "Number of regressions")
pred_m_back <- extract_predictions(m_backtracks, "Number of backtracks")
pred_fixct  <- extract_predictions(m_fixcount, "Number of fixations")

# create one dataframe with all the predictions
all_preds <- bind_rows(pred_m, pred_m_3, pred_m_reg, pred_m_back, pred_fixct)

#print ("All Predictions")
#print(all_preds)





#rescale the count-based and the duration-based measures:




log_measures <- c("Number of regressions", "Number of backtracks", 
                  "Number of fixations", "Total fixation duration", "Reading duration")
# "Rereading time" was transformed with log1p (ln(x+1))

#all_preds <- all_preds %>%
#  mutate(
#    final_pred = ifelse(measure == "Rereading time",
#                        exp(predicted) - 1,
#                        ifelse(measure %in% log_measures, exp(predicted), predicted)),
    
#    final_low = ifelse(measure == "Rereading time",
#                       exp(predicted - 1.96*SE) - 1,
 #                      ifelse(measure %in% log_measures, exp(predicted - 1.96*SE), predicted - 1.96*SE)),
#    
 #   final_high = ifelse(measure == "Rereading time",
  #                      exp(predicted + 1.96*SE) - 1,
   #                     ifelse(measure %in% log_measures, exp(predicted + 1.96*SE), predicted + 1.96*SE)),
    
    # SEs for log-transformed measures, using the delta method,
    # derivative for exp(x)-1 is the same as for exp(x), so:
    #final_SE = ifelse(measure %in% c("Rereading time", log_measures), exp(predicted) * 1.96*SE, 1.96*SE)
#  )

all_preds <- all_preds %>%
  mutate(
    final_pred = ifelse(measure == "Rereading time",
                        exp(predicted) - 1,
                        ifelse(measure %in% log_measures, exp(predicted), predicted)),
    
    final_low = ifelse(measure == "Rereading time",
                       exp(predicted - SE) - 1,
                       ifelse(measure %in% log_measures, exp(predicted - SE), predicted - SE)),
    
    final_high = ifelse(measure == "Rereading time",
                        exp(predicted + SE) - 1,
                        ifelse(measure %in% log_measures, exp(predicted + SE), predicted + SE)),
    
    # SEs for log-transformed measures, using the delta method,
    # derivative for exp(x)-1 is the same as for exp(x), so:
    final_SE = ifelse(measure %in% c("Rereading time", log_measures), exp(predicted) * SE, SE)
  )

print(all_preds)

print('Rescaled predictions')
print (all_preds)

# -------------------------------
plot <- ggplot(all_preds, aes(x = label, y = final_pred, color = label, shape = label)) +
  geom_point(size = 4, position = position_dodge(width = 0.5)) +
  geom_errorbar(aes(ymin = final_low, ymax = final_high),
                width = 0.2, position = position_dodge(width = 0.5), linewidth = 0.7) +
  facet_wrap(~ measure, nrow = 2, ncol = 3, scales = "free_y") +
  scale_color_manual(
    name = "", 
    values = c("Ungrammatical" = "red", "Grammatical" = "blue")
  ) +
  scale_shape_manual(
    name = "", 
    values = c("Ungrammatical" = 16, "Grammatical" = 17)
  ) +
  scale_x_discrete(labels = c("Grammatical" = "", "Ungrammatical" = "")) +
  labs(
    title = "Effect of Grammaticality on Eye-Tracking Measures",
    x = "Label of the sentence",
    y = "Predicted Value"
  ) +
  theme_minimal() +
  theme(
    text = element_text(size = 12, family = "Arial"),
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    axis.title = element_text(size = 12),
    axis.text = element_text(size = 10),
    legend.position = "top",
    strip.text = element_text(size = 12, face = "bold")
  )

# To display the plot in an interactive session:
print(plot)

ggsave(
  filename = "means_SE.png",  # change the filename and extension as needed
  plot = plot,               # the plot object to save
  width = 10,                # width in inches
  height = 6,                # height in inches
  dpi = 300                  # resolution in dots per inch
)


################################
# 2) Plot directly on the log scale
################################

# Here, 'predicted' is already the log-scale prediction 
# for each condition (Intercept ± label effect).
# We define log-based error bars with ±SE in log units.
# That is: (predicted - SE, predicted + SE).

all_preds_log <- all_preds %>%
  mutate(
    log_pred  = predicted,
    log_low   = predicted - SE,
    log_high  = predicted + SE
  )

plot_log <- ggplot(all_preds_log, aes(x = label, y = log_pred, color = label, shape = label)) +
  geom_point(size = 4, position = position_dodge(width = 0.5)) +
  geom_errorbar(aes(ymin = log_low, ymax = log_high),
                width = 0.2, position = position_dodge(width = 0.5), linewidth = 0.7) +
  facet_wrap(~ measure, scales = "free_y") +
  scale_color_manual(values = c("Ungrammatical" = "red", "Grammatical" = "blue")) +
  scale_shape_manual(values = c("Ungrammatical" = 16, "Grammatical" = 17)) +
  labs(
    title = "Effect of Grammaticality on Eye-Tracking Measures (Log Scale)",
    x = 'Label of the sentence',
    y = "Predicted Value (Log Scale)"
  ) +
  theme_minimal() +
  theme(
    text = element_text(size = 12, family = "Arial"),
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    axis.title = element_text(size = 12),
    axis.text = element_text(size = 10),
    legend.title = element_text(size = 12),
    legend.text = element_text(size = 10),
    legend.position = "top",
    strip.text = element_text(size = 12, face = "bold")
  )

print(plot_log)


#print(plot)
ggsave(filename = "predictions_with_SE_plot.png", plot = plot, width = 8, height = 4, dpi = 300, units = "in")


library(tidyr)
library(dplyr)

# the effect size (Ungrammatical - Grammatical) for each measure
effect_table <- all_preds %>%
  dplyr::select(measure, label, final_pred) %>%   # explicitly use dplyr::select
  tidyr::pivot_wider(names_from = label, values_from = final_pred) %>%
  dplyr::mutate(effect_size = Ungrammatical - Grammatical)

print(effect_table)

