from models.attention import AttentionLSTMDecoder
from models.cnn_encoder import CNNEncoder
from models.lstm_decoder import LSTMDecoder


def build_models(vocab, weights, model_type="cnn_lstm", fine_tune_layer4=False):
    decoder_classes = {
        "cnn_lstm": LSTMDecoder,
        "cnn_attention_lstm": AttentionLSTMDecoder,
    }
    if model_type not in decoder_classes:
        raise ValueError(f"Unknown caption model: {model_type}")
    encoder = CNNEncoder(weights=weights, spatial=model_type == "cnn_attention_lstm",
                         fine_tune_layer4=fine_tune_layer4)
    decoder = decoder_classes[model_type](len(vocab), vocab.pad_id,
                                          feature_size=encoder.feature_size)
    return encoder, decoder
