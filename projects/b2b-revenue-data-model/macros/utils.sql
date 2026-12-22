{% macro safe_ratio(num, den) %}
  ({{ num }})::numeric(18,6) / nullif(({{ den }})::numeric(18,6), 0)
{% endmacro %}

{% macro obs_date() %} cast('{{ var("observation_date") }}' as date) {% endmacro %}

{% test non_negative(model, column_name) %}
select * from {{ model }} where {{ column_name }} < 0
{% endtest %}

{% test between_0_and_1(model, column_name) %}
select * from {{ model }} where {{ column_name }} < 0 or {{ column_name }} > 1
{% endtest %}
