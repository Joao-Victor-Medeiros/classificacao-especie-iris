library(nnet)
library(caret)

# Normalize the data (min-max scaling, required for neural networks)
preproc    <- preProcess(train_data[, 1:4], method = c("range"))
train_norm <- predict(preproc, train_data)
test_norm  <- predict(preproc, test_data)

# Train the Neural Network model
# size: number of units in the hidden layer
# decay: parameter for weight decay (regularization)
set.seed(42) # for reproducibility
nn_model <- nnet(Species ~ ., data = train_norm, size = 5, decay = 0.01, trace = FALSE, MaxNWts = 10000)

# Display model details
print(summary(nn_model))

# Make predictions on the test data (output probabilities)
nn_probabilities <- predict(nn_model, newdata = test_norm, type = "raw")

# Convert probabilities to class labels
nn_predictions <- as.factor(colnames(nn_probabilities)[apply(nn_probabilities, 1, which.max)])

# Ensure levels match
levels(nn_predictions) <- levels(test_norm$Species)

# Evaluate the model
nn_accuracy <- sum(nn_predictions == test_norm$Species) / length(nn_predictions)
nn_confusion_matrix <- table(Actual = test_norm$Species, Predicted = nn_predictions)

print(paste("Neural Network Accuracy:", round(nn_accuracy, 4)))
print("Neural Network Confusion Matrix:")
print(nn_confusion_matrix)

# Calculate precision, recall, and F1-score for each class
nn_metrics <- confusionMatrix(nn_predictions, test_norm$Species)
print("Neural Network Metrics:")
print(nn_metrics)
