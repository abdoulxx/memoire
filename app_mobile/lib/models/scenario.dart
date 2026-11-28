/// Les quatre scenarios de derive du cahier des charges mobile (A2), dans
/// l'ordre du selecteur : Soudaine, Incrementale, Graduelle, Recurrente.
enum Scenario {
  soudaine('s1_soudaine', 'Soudaine (S1)'),
  incrementale('s2_incrementale', 'Incrémentale (S2)'),
  graduelle('s3_graduelle', 'Graduelle (S3)'),
  recurrente('s4_recurrente', 'Récurrente (S4)');

  final String assetKey;
  final String label;

  const Scenario(this.assetKey, this.label);

  String get assetPath => 'assets/simulation/$assetKey.json';
}
