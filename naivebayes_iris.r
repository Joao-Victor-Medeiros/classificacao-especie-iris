# -------------------------------------------------------------------------
# Engenharia de Machine Learning: Classificação com Naive Bayes
# Dataset: Iris
# -------------------------------------------------------------------------

# 1. CARREGAMENTO DAS BIBLIOTECAS
library(e1071)
library(caret)
library(caTools)
library(ggplot2) # <-- Adicionado para a visualização da matriz

# 2. CONFIGURAÇÃO E CARREGAMENTO DOS DADOS
data(iris)

# Certificando que a variável alvo é um fator
iris$Species <- as.factor(iris$Species)

# 3. DIVISÃO DOS DADOS (TRAIN / TEST SPLIT)
set.seed(42) # para reprodutibilidade
split <- caTools::sample.split(iris$Species, SplitRatio = 0.7)
train_data <- subset(iris, split == TRUE)
test_data  <- subset(iris, split == FALSE)

print(paste("Training data size:", nrow(train_data)))
print(paste("Testing data size:", nrow(test_data)))

# 4. TREINAMENTO DO MODELO (NAIVE BAYES)
# Usando o pacote e1071 já carregado no seu script original
naive_bayes_model <- naiveBayes(Species ~ ., data = train_data)

# 5. PREVISÕES NOS DADOS DE TESTE
nb_predictions <- predict(naive_bayes_model, newdata = test_data)

# 6. AVALIAÇÃO DE PERFORMANCE
# Padrão de Engenharia: Passando os vetores de fatores diretamente para o caret
nb_metrics <- caret::confusionMatrix(nb_predictions, test_data$Species)
print("Naive Bayes Metrics:")
print(nb_metrics)

# -------------------------------------------------------------------------
# GERANDO A IMAGEM DA MATRIZ DE CONFUSÃO (HEATMAP)
# -------------------------------------------------------------------------

# Convertendo a tabela do caret em data frame para o ggplot
df_nb_cm <- as.data.frame(nb_metrics$table)

ggplot(data = df_nb_cm, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  # Usando uma paleta de cores roxa/púrpura para diferenciar dos outros modelos
  scale_fill_gradient(low = "#f2f0f7", high = "#6a51a3") + 
  geom_text(aes(label = Freq), vjust = 1, size = 6, fontface = "bold") +
  theme_minimal() +
  labs(title = "Matriz de Confusão - Naive Bayes",
       x = "Valores Reais (Reference)",
       y = "Valores Preditos (Prediction)",
       fill = "Contagem") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
        axis.text = element_text(size = 11, face = "bold"))