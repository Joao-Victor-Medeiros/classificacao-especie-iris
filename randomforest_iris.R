# -------------------------------------------------------------------------
# Engenharia de Machine Learning: Classificação com Random Forest
# Dataset: Iris
# -------------------------------------------------------------------------

# 1. CARREGAMENTO DAS BIBLIOTECAS (Agora vai funcionar!)
library(randomForest)
library(caret)
library(caTools)

# 2. CONFIGURAÇÃO E CARREGAMENTO DOS DADOS
set.seed(42) 
data(iris)
iris$Species <- as.factor(iris$Species)

# 3. DIVISÃO DOS DADOS (TRAIN / TEST SPLIT)
split <- caTools::sample.split(iris$Species, SplitRatio = 0.7)
train_data <- subset(iris, split == TRUE)
test_data  <- subset(iris, split == FALSE)

# 4. TREINAMENTO DO MODELO
rf_model <- randomForest(
  Species ~ ., 
  data = train_data, 
  ntree = 500, 
  importance = TRUE
)

# 5. EXIBIR RESULTADOS E PREVISÃO
print(rf_model)

predictions <- predict(rf_model, newdata = test_data)

# 6. AVALIAÇÃO
evaluation <- confusionMatrix(predictions, test_data$Species)
print(evaluation)

# 7. IMPORTÂNCIA DAS VARIÁVEIS
print(importance(rf_model))
varImpPlot(rf_model, main = "Importância das Variáveis - Random Forest")