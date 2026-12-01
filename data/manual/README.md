# Manual attention sources

Drop CSVs here with columns `date,ticker,source,views` (daily or weekly rows).
Weekly rows should be dated on the Thursday that ends the week.

* `source=gtrends`: Google Trends export (trends.google.com). Average several pulls
  and stitch long histories with `attnfactor.data.search_index.stitch_windows`.
* `source=baidu`: Baidu Index export (index.baidu.com).
* `source=rednote`: weekly note counts for a brand keyword, collected by hand from
  the RedNote search page. Record the keyword and the collection date in a comment
  column. Don't scrape; RedNote's terms forbid automated collection.

Each source becomes its own z-scored signal and joins the composite automatically.
