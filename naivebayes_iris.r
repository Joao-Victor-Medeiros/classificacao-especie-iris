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