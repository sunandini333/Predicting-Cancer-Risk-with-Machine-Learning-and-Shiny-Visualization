library(tidyverse)
library(caret)        
library(randomForest) 
#install.packages("nnet")
library(nnet)
#install.packages("VGAM")
library(VGAM)       
library(pROC)         
library(ggplot2)
library(RColorBrewer)

# For visualization
#install.packages("corrplot")
library(corrplot)
library(reshape2)

# Load CSV with proper column name handling
df <- read.csv("cancer_dataset.csv", check.names = FALSE)

# Check structure
str(df)
summary(df)

# Convert categorical to factor
df$Gender <- as.factor(df$Gender)
#df$Alcohol.use <- factor(df$Alcohol.use, levels = c("Low", "Medium", "High"), ordered = TRUE)
#df$Genetic.Risk <- factor(df$Genetic.Risk, levels = c("Low", "Medium", "High"), ordered = TRUE)
#df$Smoking <- factor(df$Smoking, levels = c("Low", "Medium", "High"), ordered = TRUE)

# Target variable (Risk Level)
df$Level <- factor(df$Level, levels = c("Low", "Medium", "High"), ordered = TRUE)



# Distribution of Risk Levels
ggplot(df, aes(x = Level, fill = Level)) +
  geom_bar() + theme_minimal() +
  labs(title = "Distribution of Cancer Risk Levels")

# Risk vs Smoking
ggplot(df, aes(x = Smoking, fill = Level)) +
  geom_bar(position = "fill") +
  labs(title = "Smoking vs Cancer Risk (Proportion)", y = "Proportion")

# Correlation Heatmap (for numeric features)
num_df <- df %>% select(where(is.numeric))
corr_matrix <- cor(num_df, use = "pairwise.complete.obs")
corrplot(corr_matrix, method = "color", col = brewer.pal(8, "RdYlBu"))











#install.packages("xgboost")
#install.packages("lightgbm", repos = "https://cran.r-project.org")  # sometimes needs devtools
#install.packages("caret")   # for preprocessing
#install.packages("Matrix")



# Convert categorical predictors into dummy variables
library(caret)
# Split first
set.seed(123)
train_index <- createDataPartition(df$Level, p = 0.8, list = FALSE)
train <- df[train_index, ]
test  <- df[-train_index, ]

# Preprocess (dummy encoding) only on training - exclude Patient Id if it exists
# Create dummyVars using column selection instead of formula to handle spaces in names
feature_cols <- setdiff(names(train), c("Level", "Patient Id"))

# Create a subset of training data with only feature columns
train_features <- train[, feature_cols, drop = FALSE]

# Create dummyVars using the . notation which works better with spaces
dummies <- dummyVars(~ ., data = train_features)

train_transformed <- data.frame(predict(dummies, newdata = train_features))
train_transformed$Level <- train$Level

test_features <- test[, feature_cols, drop = FALSE]
test_transformed <- data.frame(predict(dummies, newdata = test_features))
test_transformed$Level <- test$Level

# --- Fix: ensure test has same columns as train ---
missing_cols <- setdiff(names(train_transformed), names(test_transformed))
for (col in missing_cols) {
  if (col != "Level") test_transformed[[col]] <- 0
}

# Reorder columns to match train
test_transformed <- test_transformed[, names(train_transformed)]

# Convert to matrices
X_train <- as.matrix(train_transformed[, -ncol(train_transformed)])
y_train <- train_transformed$Level

X_test <- as.matrix(test_transformed[, -ncol(test_transformed)])
y_test <- test_transformed$Level

# Encode target as numeric for XGBoost
#y_train_num <- as.numeric(y_train) - 1
#y_test_num  <- as.numeric(y_test) - 1

# Create DMatrix
#dtrain <- xgb.DMatrix(data = X_train, label = y_train_num)
#dtest  <- xgb.DMatrix(data = X_test, label = y_test_num)

# Train model
#xgb_model <- xgboost(
# data = dtrain,
# max.depth = 6,
#eta = 0.1,
# nrounds = 200,
# objective = "multi:softprob",
# num_class = length(levels(y_train)),
# verbose = 1
#)

# Predictions
#pred_probs <- predict(xgb_model, dtest)
#pred_matrix <- matrix(pred_probs, ncol = length(levels(y_train)), byrow = TRUE)
#pred_labels <- max.col(pred_matrix) - 1
#pred_factor <- factor(pred_labels, levels = 0:2, labels = levels(y_train))

#confusionMatrix(pred_factor, y_test)


#xgb_roc <- roc(response = (y_test == class_to_plot),
# predictor = xgb_probs[, class_to_plot])

#lgb_roc <- roc(response = (y_test == class_to_plot),
# predictor = lgb_probs[, class_to_plot])













library(lightgbm)

# LightGBM requires numeric labels (starting from 0)
y_train_num <- as.numeric(y_train) - 1
y_test_num  <- as.numeric(y_test) - 1

dtrain <- lgb.Dataset(data = X_train, label = y_train_num)

params <- list(
  objective = "multiclass",
  num_class = length(levels(y_train)),
  learning_rate = 0.1,
  num_leaves = 31,
  metric = "multi_error"
)

lgb_model <- lgb.train(
  params,
  dtrain,
  nrounds = 200
)

# Predictions
pred_probs <- predict(lgb_model, X_test)
pred_matrix <- matrix(pred_probs, ncol = length(levels(y_train)), byrow = TRUE)
pred_labels <- max.col(pred_matrix) - 1
pred_factor <- factor(pred_labels, levels = 0:2, labels = levels(y_train))

confusionMatrix(pred_factor, y_test)

library(magrittr)  # OR library(dplyr) OR library(tidyverse)

#xgb.importance(model = xgb_model) %>% 
#xgb.plot.importance()


# XGBoost feature importance
#xgb.importance(model = xgb_model) %>% xgb.plot.importance()

# LightGBM feature importance
lgb.importance(lgb_model)



library(pROC)

### --- 1. Probabilities from each model ---



# XGBoost
#xgb_probs <- predict(xgb_model, dtest)
#xgb_probs <- matrix(xgb_probs, ncol = length(levels(y_train)), byrow = TRUE)
#colnames(xgb_probs) <- levels(y_train)

# LightGBM
lgb_probs <- predict(lgb_model, X_test)
lgb_probs <- matrix(lgb_probs, ncol = length(levels(y_train)), byrow = TRUE)
colnames(lgb_probs) <- levels(y_train)

### --- 2. Choose one class for comparison (e.g. "High") ---
class_to_plot <- "High"


#xgb_roc <- roc(response = as.numeric(y_test == class_to_plot),
#               predictor = xgb_probs[,class_to_plot])

lgb_roc <- roc(response = as.numeric(y_test == class_to_plot),
               predictor = lgb_probs[,class_to_plot])

### --- 3. Plot all ROC curves together ---
#plot(rf_roc, col="blue", lwd=2, main=paste("ROC Comparison for", class_to_plot))


library(pROC)


# Plot XGBoost ROC first
#plot(xgb_roc,
#     col = "red",
#     lwd = 3,
#     main = paste("ROC Comparison for", class_to_plot))

# Add LightGBM ROC
plot(lgb_roc,
     col = "green",
     lwd = 3,
     main = paste("ROC Curve for", class_to_plot))

# Add legend with AUC values
legend("bottomright",
       legend = c(
         paste("LGBM (AUC =", round(auc(lgb_roc), 3), ")")
       ),
       col = c("green"),
       lwd = 3)

































# Shiny Application Code











# Load Shiny library
library(shiny)

ui <- fluidPage(
  titlePanel("Cancer Risk Prediction"),
  sidebarLayout(
    sidebarPanel(
      # Basic Demographics
      numericInput("age", "Age:", value = 40, min = 1, max = 100),
      selectInput("gender", "Gender:", choices = c("Male" = 1, "Female" = 0)),
      
      # Lifestyle Factors
      numericInput("smoking", "Smoking (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("alcohol", "Alcohol Use (1-8 scale):", value = 4, min = 1, max = 8),
      
      # Environmental Factors
      numericInput("air_pollution", "Air Pollution (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("dust_allergy", "Dust Allergy (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("occupational_hazards", "Occupational Hazards (1-8 scale):", value = 4, min = 1, max = 8),
      
      # Health Factors
      numericInput("genetic_risk", "Genetic Risk (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("chronic_lung_disease", "Chronic Lung Disease (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("balanced_diet", "Balanced Diet (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("obesity", "Obesity (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("passive_smoker", "Passive Smoker (1-8 scale):", value = 4, min = 1, max = 8),
      
      # Symptoms
      numericInput("chest_pain", "Chest Pain (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("coughing_blood", "Coughing of Blood (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("fatigue", "Fatigue (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("weight_loss", "Weight Loss (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("shortness_breath", "Shortness of Breath (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("wheezing", "Wheezing (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("swallowing_difficulty", "Swallowing Difficulty (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("clubbing_nails", "Clubbing of Finger Nails (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("frequent_cold", "Frequent Cold (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("dry_cough", "Dry Cough (1-8 scale):", value = 4, min = 1, max = 8),
      numericInput("snoring", "Snoring (1-8 scale):", value = 4, min = 1, max = 8),
      
      br(),
      actionButton("predict_btn", "Predict Cancer Risk", class = "btn-primary")
    ),
    mainPanel(
      h3("Prediction Result"),
      verbatimTextOutput("prediction"),
      br(),
      h4("Input Summary"),
      verbatimTextOutput("input_summary")
    )
  )
)

# server.R
server <- function(input, output) {
  
  # Reactive expression for prediction
  prediction_result <- eventReactive(input$predict_btn, {
    tryCatch({
      # Create new data frame with all user inputs matching the training data structure
      # Note: We don't include Level (target) or Patient Id (identifier) as these are not input features
      
      # Create a list first, then convert to data frame
      new_data_list <- list(
        "Age" = as.numeric(input$age),
        "Gender" = as.numeric(input$gender),
        "Smoking" = as.numeric(input$smoking),
        "Alcohol use" = as.numeric(input$alcohol),
        "Air Pollution" = as.numeric(input$air_pollution),
        "Dust Allergy" = as.numeric(input$dust_allergy),
        "OccuPational Hazards" = as.numeric(input$occupational_hazards),
        "Genetic Risk" = as.numeric(input$genetic_risk),
        "chronic Lung Disease" = as.numeric(input$chronic_lung_disease),
        "Balanced Diet" = as.numeric(input$balanced_diet),
        "Obesity" = as.numeric(input$obesity),
        "Passive Smoker" = as.numeric(input$passive_smoker),
        "Chest Pain" = as.numeric(input$chest_pain),
        "Coughing of Blood" = as.numeric(input$coughing_blood),
        "Fatigue" = as.numeric(input$fatigue),
        "Weight Loss" = as.numeric(input$weight_loss),
        "Shortness of Breath" = as.numeric(input$shortness_breath),
        "Wheezing" = as.numeric(input$wheezing),
        "Swallowing Difficulty" = as.numeric(input$swallowing_difficulty),
        "Clubbing of Finger Nails" = as.numeric(input$clubbing_nails),
        "Frequent Cold" = as.numeric(input$frequent_cold),
        "Dry Cough" = as.numeric(input$dry_cough),
        "Snoring" = as.numeric(input$snoring)
      )
      
      # Convert to data frame
      new_data <- data.frame(new_data_list, stringsAsFactors = FALSE, check.names = FALSE)
      
      # Debug: Print column names to check
      cat("New data columns:", paste(names(new_data), collapse = ", "), "\n")
      cat("Training feature columns:", paste(feature_cols, collapse = ", "), "\n")
      
      # Create feature subset matching training (only the columns used for dummyVars)
      new_data_features <- new_data[, feature_cols, drop = FALSE]
      
      # Apply the same dummyVars transformation used for training
      new_data_transformed <- predict(dummies, newdata = new_data_features) %>% data.frame()
      
      # Get feature column names (excluding Level which is the target)
      feature_cols_transformed <- names(train_transformed)[names(train_transformed) != "Level"]
      
      # Ensure all columns from training are present (add missing columns as 0)
      missing_cols <- setdiff(feature_cols_transformed, names(new_data_transformed))
      for (col in missing_cols) {
        new_data_transformed[[col]] <- 0
      }
      
      # Reorder columns to match training data (features only)
      new_data_transformed <- new_data_transformed[, feature_cols_transformed]
      
      # Convert to matrix for LightGBM prediction
      X_new <- as.matrix(new_data_transformed)
      
      # Make prediction
      pred_probs <- predict(lgb_model, X_new)
      pred_matrix <- matrix(pred_probs, ncol = length(levels(y_train)), byrow = TRUE)
      pred_labels <- max.col(pred_matrix) - 1
      pred_factor <- factor(pred_labels, levels = 0:2, labels = levels(y_train))
      
      # Get probability for the predicted class
      max_prob <- max(pred_matrix[1, ])
      
      list(
        prediction = as.character(pred_factor),
        confidence = round(max_prob * 100, 1),
        probabilities = round(pred_matrix[1, ] * 100, 1)
      )
      
    }, error = function(e) {
      list(error = paste("Error in prediction:", e$message))
    })
  })
  
  # Display prediction result
  output$prediction <- renderText({
    result <- prediction_result()
    if (!is.null(result$error)) {
      result$error
    } else {
      paste("Predicted Cancer Risk Level:", result$prediction, 
            "\nConfidence:", result$confidence, "%",
            "\n\nProbabilities:",
            "\nLow:", result$probabilities[1], "%",
            "\nMedium:", result$probabilities[2], "%", 
            "\nHigh:", result$probabilities[3], "%")
    }
  })
  
  # Display input summary
  output$input_summary <- renderText({
    if (input$predict_btn == 0) {
      "Click 'Predict Cancer Risk' to see results"
    } else {
      paste("Input Values:",
            "\nAge:", input$age,
            "\nGender:", ifelse(input$gender == 1, "Male", "Female"),
            "\nSmoking:", input$smoking,
            "\nAlcohol Use:", input$alcohol,
            "\nAir Pollution:", input$air_pollution,
            "\nDust Allergy:", input$dust_allergy,
            "\n... and", (23-6), "other health factors")
    }
  })
}

shinyApp(ui = ui, server=server)