library(nnet)
library(caret)

confusionMatrix(nn_confusion_matrix)

# For nnet, it's often easier if the target is numerically encoded (1, 2, 3) or one-hot encoded.
# However, nnet can also handle factors directly for classification.
# Let's use the factor directly.

# Train the Neural Network model
# size: number of units in the hidden layer
# decay: parameter for weight decay (regularization)
set.seed(42) # for reproducibility
nn_model <- nnet(Species ~ ., data = train_data, size = 5, decay = 0.01, trace = FALSE, MaxNWts = 10000)

# Display model details
print(summary(nn_model))

# Make predictions on the test data (output probabilities)
nn_probabilities <- predict(nn_model, newdata = test_data, type = "raw")

# Convert probabilities to class labels
nn_predictions <- as.factor(colnames(nn_probabilities)[apply(nn_probabilities, 1, which.max)])

# Ensure levels match
levels(nn_predictions) <- levels(test_data$Species)

# Evaluate the model
nn_accuracy <- sum(nn_predictions == test_data$Species) / length(nn_predictions)
nn_confusion_matrix <- table(Actual = test_data$Species, Predicted = nn_predictions)

print(paste("Neural Network Accuracy:", round(nn_accuracy, 4)))
print("Neural Network Confusion Matrix:")
print(nn_confusion_matrix)

# Calculate precision, recall, and F1-score for each class
nn_metrics <- confusionMatrix(nn_confusion_matrix)
print("Neural Network Metrics:")
print(nn_metrics$byClass)
