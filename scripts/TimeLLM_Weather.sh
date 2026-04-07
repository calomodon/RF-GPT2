model_name=TimeLLM
train_epochs=10
learning_rate=0.01
llama_layers=32
batch_size=8

comment='TimeLLM-Weather'
export USE_LIBUV=0

# 单GPU训练，不使用DeepSpeed
export PYTHONPATH=$PWD:$PYTHONPATH
python run_main.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./data/weather/ \
  --data_path weather.csv \
  --model_id weather_512_96 \
  --model $model_name \
  --data Weather \
  --features M \
  --seq_len 512 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 2 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --d_model 32 \
  --d_ff 32 \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --llm_model GPT2 \
  --llm_dim 768 \
  --llm_layers $llama_layers \
  --train_epochs $train_epochs \
  --num_workers 0 \
  --model_comment $comment
