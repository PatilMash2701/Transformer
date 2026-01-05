import torch
import torch.nn as nn
import math

class LayerNormalization(nn.Module):   #nn.Module is base class for all the neural network
    
    def __init__(self,features:int,eps:float=10**-6)->None:
        super().__init__()      #super() is used to call parent class(nn.Module)
        self.eps = eps
        self.alpha=nn.Parameter(torch.ones(features)) #alpha is a learnable parameter  # alpha==1's becuase we multiplt alpha to mean
        self.bias=nn.Parameter(torch.zeros(features))#bias is a learnable parameter    #bias==0's becuase we add bias to mean*alpha

    def forward(self,x):
        #x:(batch,seq_len,hidden_size)
        #keep the dimension for broadcasting
        mean = x.mean(dim=-1,keepdim=True) #(batch,seq_len,1)
        #keep the dimention for broadcasting
        std = x.std(dim=-1,keepdim=True) #(batch,seq_len,1)
        #eps is to prevent dividing by zero or when std is very small
        return self.alpha * (x-mean)/(std+self.eps) + self.bias
    

class FeedForwardBlock(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.linear_1=nn.Linear(d_model, d_ff) 
        self.dropout= nn.Dropout(dropout)
        self.linear_2=nn.Linear(d_ff, d_model) 

    def forward(self,x):
        #(batch, seq_len, d_model) -->(batch, seq_len, d_ff) -->(batch, seq_len, d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

class InputEmbeddings(nn.Module):

    def __init__(self, d_model: int, vocab_size: int)-> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model) #this is embidding matrix creation of size(vocab_size,d_model)

    def forward(self ,x):
        #(batch,seq_len) -->(batch ,seq_len ,d_model)
        #multiply by sqrt(d_model) to scale the embeddings according to the Paper
        return self.embedding(x) * math.sqrt(self.d_model)
    
class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, seq_len: int, dropout: float)-> None:
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len   #seq_len is the maximum sequence length(means no of words in the biggest sentence in the dataset)
        #becuase we need to precalculate positional encoding according to maximum position our words can go
        self.dropout = nn.Dropout(dropout)
        #create a matrix of shape (seq_len, d_model)
        pe = torch.zeroes(seq_len, d_model)
        #create a vector of shape (seq_len)
        position = torch.arrange(0, seq_len, dtype=torch.float).unsqueeze(1) # (seq_len , 1)
        #create a vector of shape (d_model)
        div_term = torch.exp(torch.arrage(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        #apply sine to even indices
        pe[:, 0::2] =torch.sin(position * div_term)
        #apply cos to odd indices
        pe[:, 1::2] =torch.cos(position * div_term)
        #add a batch dimention to the positional encoding
        pe=pe.unsqueeze(0) #(1,seq_len,d_model)
        #Register positional encoding as a buffer
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + (self.pe[: , :x.size(1) ,:]).requires_grad(False) #(batch,seq_len,d_model)
        return self.dropout(x)
    
class ResidualConnection(nn.Module):

    def __init__(self, features: int,dropout: float)-> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))  #the output given to the multihead attention or feed forward layer is normalise
    
    
class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model #Embedding vector size
        self.h = h             #number of heads
        #Make sure d_model is divisible by h
        assert d_model % h == 0 , "d_model is not divisible by h"
        
        self.d_k = d_model // h #dimention of vector seen by each head
        self.w_q = nn.Linear(d_model, d_model, bias=False) #Wq
        self.w_k = nn.Linear(d_model, d_model, bias=False) #Wk
        self.w_v = nn.Linear(d_model, d_model, bias=False) #Wv
        self.w_o = nn.Linear(d_model, d_model, bias=False) #Wo
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout:nn.Dropout): #separated query,key,value are given in saperated format according to heads
        #query,key,value:(batch, h, seq_len, d_k) : for h=0 d_k=0 to 64 ,for h=1 d_k=65 to 128
        d_k=query.shape[-1]
        #Just apply the formula from the paper
        #(batch, h ,seq_len, d_k)*(batch , h, d_k ,seq_len) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2,-1)) / math.sqrt(d_k)
        if mask is not None:  # means if mask exists
            attention_scores.masked_fill_(mask == 0,-1e9)
        attention_scores = attention_scores.softmax(dim=-1)# (batch , h ,seq_len ,seq_len) #apply the softmax
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        #attention scores * v == (batch, h, seq_len, seq_len) * (batch, h, seq_len, d_k) --> (batch, h, seq_len, d_k)
        #return attention scores which can be used for visualization
        return (attention_scores @ value), attention_scores
    
    def forward(self, q, k, v, mask):
        query = self.w_q(q) #(batch , seq_len, seq_len)*(batch, seq_len, d_model)-->(batch, seq_len, d_model)
        key = self.w_k(k)  #dimention same as above
        value = self.w_v(v) #dimention same as above
        #query,key,value:(batch, seq_len, d_model)
        #but function attention accepts query,key,value:(batch, h, seq_len, d_k)
        #So want to transform (batch, seq_len, d_model) =>(batch, h, seq_len, d_k)
        #answer:(batch, seq_len, d_model)--(view change)--> (batch, seq_len, h, d_k) --(transpose)--> (batch, h, seq_len, d_k)
        #split:according to heads
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1,2) #transpose with dim no 1 and 2
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1,2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1,2)
        #calculate attention
        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)
        #mix:combine all head together
        # (batch, h, seq_len, d_k) --transpose--> (batch, seq_len, h, d_k) --view change--> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k) # middle dimention get adjust according to the last dimention

        #multiply by Wo
        #(batch, seq_len, d_model) --> (batch, seq_len, d_model)
        return self.w_o(x)

class EncoderBlock(nn.Module):

    def __init__(self, features:int, self_attention_block:MultiHeadAttentionBlock, feed_forward_block:FeedForwardBlock, dropout: float)-> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x:self.self_attention_block(x,x,x,src_mask))
        x= self.residual_connections[1](x, self.feed_forward_block)
        return x

class Encoder(nn.Module):

    def __init__(self, features:int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x= layer(x, mask)
        return self.norm(x)
    
class DecoderBlock(nn.Module):

    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, cross_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(3)])

        def forward(self, x, encoder_output, src_mask , tgt_mask):
            x= self.residual_coonections[0](x, lambda x:self.self_attention_block(x,x,x,tgt_mask))
            x= self.residual_connections[1](x, lambda x:self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
            x= self.residual_connections[2](x, self.feed_forward_block)
            return x
        
class Decoder(nn.Module):

    def __init__(self, features: int , layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)
    
    def forward(self, x, encoder_ouput, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_ouput, src_mask, tgt_mask)
        return self.norm(x)
    
class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        #(batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        return self.proj(x)
    
class Transformer(nn.Module):

    def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: InputEmbeddings, tgt_embed: InputEmbeddings, src_pos: PositionalEncoding, tgt_pos: PositionalEncoding, projection_layer: ProjectionLayer) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        #(batch, seq_len, d_model)
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)
    
    def decode(self, encoder_ouput: torch.Tensor, src_mask: torch.Tensor, tgt:torch.Tensor, tgt_mask: torch.Tensor):
        #(batch, seq_len, d_model)
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt,encoder_ouput, src_mask, tgt_mask)
    
    def project(self, x):
        #(batch, seq_len, vocab_size)
        return self.projection_layer(x)
    
#below is not a class just funtion to call transformer class
#create the values for passing Transformer class as a arguments
def build_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_len: int, tgt_seq_len: int, d_model: int=512, N: int=6, h: int=8,dropout: float=0.1, d_ff: int=2048) -> Transformer:
    #create the embedding layers
    #just create the object because the input using forward get called in class Transformer ,we just have to radimate object
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

    #create the positional encoding layers
    src_pos = PositionalEncoding(d_model, src_seq_len , dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    #create the encoder layers
    encoder_blocks = []
    for _ in range(N):
        #create the object of MultiheadAttentionBlock
        encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        #create the object of FeedForwordblock
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        #Now to create object of EncoderBlock we have to pass object of multiheadAttention and feedforward to encoderblock
        encoder_block = EncoderBlock(d_model, encoder_self_attention_block, feed_forward_block, dropout)
        #add object of encoderblock to encoder_blocks (which works as layers in class Encoder)
        encoder_blocks.append(encoder_block)

    #create the decoder blocks
    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, d_ff, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(d_model, decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    #create the encoder and decoder
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

    #create the projection layer object
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    #create the transformer object
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)

    #Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer





    


