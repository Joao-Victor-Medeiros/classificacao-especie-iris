# Install and load necessary packages (if not already installed)
install.packages("e1071")
install.packages("caret")
install.packages("caTools")

library(e1071)
library(caret)
library(caTools)

# Load the built-in iris dataset
data(iris)

# Or, if loading from a CSV file (assuming it's in the current directory):
# iris_df <- read.csv("iris_dataset.csv")
# colnames(iris_df)[5] <- "Species" # Ensure the target column is named 'Species' if it's 'class'

# Display the first few rows and structure of the dataset
print(head(iris))
print(str(iris))

# Ensure the target variable (Species) is a factor
iris$Species <- as.factor(iris$Species)
print(str(iris))

# Split the data into training and testing sets (70% train, 30% test)
set.seed(42) # for reproducibility
split <- caTools::sample.split(iris$Species, SplitRatio = 0.7)
train_data <- subset(iris, split == TRUE)
test_data <- subset(iris, split == FALSE)

print(paste("Training data size:", nrow(train_data)))
print(paste("Testing data size:", nrow(test_data)))

# -------------------------------------------------------------------------
# Naive Bayes - Treinamento
# -------------------------------------------------------------------------
nb_model <- naiveBayes(Species ~ ., data = train_data)
print(nb_model)

# Previsoes
nb_predictions <- predict(nb_model, newdata = test_data)

# Avaliacao
nb_accuracy <- sum(nb_predictions == test_data$Species) / length(nb_predictions)
print(paste("Naive Bayes Accuracy:", round(nb_accuracy, 4)))

print("Naive Bayes Confusion Matrix:")
nb_confusion_matrix <- table(Actual = test_data$Species, Predicted = nb_predictions)
print(nb_confusion_matrix)

print("Naive Bayes Metrics (Precision, Recall, F1):")
nb_metrics <- confusionMatrix(nb_predictions, test_data$Species)
print(nb_metrics)