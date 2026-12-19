select trip_id::varchar as trip_id, t::double as t_s, ax, ay, gz, ah_f, gz_f
from read_parquet('{{ var("outputs_dir") }}/signals.parquet')
