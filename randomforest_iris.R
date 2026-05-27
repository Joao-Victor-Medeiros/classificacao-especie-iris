library(randomForest)
library(caret)
library(ggplot2) # <-- Garante a biblioteca para a visualização

# [Configuração inicial dos dados - assumindo que train_data e test_data existem]
# set.seed(42)
# split <- caTools::sample.split(iris$Species, SplitRatio = 0.7)
# train_data <- subset(iris, split == TRUE)
# test_data  <- subset(iris, split == FALSE)

# 1. TREINAMENTO DO MODELO (RANDOM FOREST)
set.seed(42) # Para reprodutibilidade do sorteio das árvores
random_forest_model <- randomForest(Species ~ ., data = train_data, ntree = 500)

# Exibe detalhes do modelo e erro OOB (Out-of-Bag)
print(random_forest_model)

# 2. PREVISÕES NOS DADOS DE TESTE
rf_predictions <- predict(random_forest_model, newdata = test_data)

# 3. AVALIAÇÃO MATEMÁTICA E MÉTRICAS
rf_accuracy <- sum(rf_predictions == test_data$Species) / length(rf_predictions)
print(paste("Random Forest Accuracy:", round(rf_accuracy, 4)))

# Padrão de Engenharia: Passando os vetores diretamente para evitar eixos invertidos
rf_metrics <- caret::confusionMatrix(rf_predictions, test_data$Species)
print("Random Forest Metrics:")
print(rf_metrics)

# -------------------------------------------------------------------------
# GERANDO A IMAGEM DA MATRIZ DE CONFUSÃO (HEATMAP)
# -------------------------------------------------------------------------

# Convertendo a tabela do caret em data frame para o ggplot
df_rf_cm <- as.data.frame(rf_metrics$table)

ggplot(data = df_rf_cm, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  # Usando uma paleta de cores diferente (tons de verde) para diferenciar da rede neural
  scale_fill_gradient(low = "#e5f5f0", high = "#238b45") + 
  geom_text(aes(label = Freq), vjust = 1, size = 6, fontface = "bold") +
  theme_minimal() +
  labs(title = "Matriz de Confusão - Random Forest",
       x = "Valores Reais (Reference)",
       y = "Valores Preditos (Prediction)",
       fill = "Contagem") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
        axis.text = element_text(size = 11, face = "bold"))