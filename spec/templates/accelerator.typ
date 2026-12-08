#import "/src.typ": load_chip, load_config
#import "/chip.typ": total_nr_instantiated_columns, get_constraint_interaction_count
#import "/expr.typ": type_to_code

#let chip-table(file) = {
  let config = load_config()
  let chip = load_chip("/src/" + file + ".toml", config)
  let width = total_nr_instantiated_columns(chip, config)
  let fields = chip.variables.pairs()
    .filter(((category, _)) => category in config.variables.categories.instantiated)
    .map(((_, vars)) => vars).flatten()
  let lookups = (:)
  for relation in chip.constraints.values().flatten() {
    if relation.kind == "interaction" {
      let n = lookups.at(relation.tag, default: 0)
      lookups.insert(relation.tag, n + get_constraint_interaction_count(relation))
    }
  }

  block(above: .8em, below: .4em)[*#raw(chip.name)* · #width columns · #raw("src/" + file + ".toml")]
  table(
    columns: (auto, auto, 1fr),
    align: left + top,
    stroke: none,
    inset: (x: 4pt, y: 2pt),
    table.header([*Field*], [*Type*], [*Meaning*], table.hline(stroke: .6pt)),
    ..fields.map(v => (
      raw(v.name), type_to_code(v.type),
      [#if v.at("precomputed", default: false) { [Fixed. ] }#eval(v.desc, mode: "markup")],
    )).flatten(),
  )
  [*Lookup entries per row.* #lookups.pairs().map(((tag, n)) => [#raw(tag) (#n)]).join([, ]).]
}
