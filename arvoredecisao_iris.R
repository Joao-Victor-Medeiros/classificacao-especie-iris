library(rpart)
library(rpart.plot)

# Train the Decision Tree model
decision_tree_model <- rpart(Species ~ ., data = train_data, method = "class")

# Display the tree structure (optional)
print(decision_tree_model)

# Plot the decision tree
rpart.plot(decision_tree_model, type = 4, extra = 101, fallen.leaves = TRUE, main = "Decision Tree for Iris Dataset")

dt_predictions <- predict(decision_tree_model, newdata = test_data, type = "class")

# Evaluate the model
dt_accuracy <- sum(dt_predictions == test_data$Species) / length(dt_predictions)
dt_confusion_matrix <- table(Actual = test_data$Species, Predicted = dt_predictions)

print(paste("Decision Tree Accuracy:", round(dt_accuracy, 4)))
print("Decision Tree Confusion Matrix:")
print(dt_confusion_matrix)

# Calculate precision, recall, and F1-score for each class
dt_metrics <- confusionMatrix(dt_confusion_matrix)
print("Decision Tree Metrics:")
print(dt_metrics$byClass)