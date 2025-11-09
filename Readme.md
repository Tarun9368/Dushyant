```mermaid
flowchart TD
    A[Config YAML] --> B[Data Ingestion]
    B --> C[Data Preparation]
    C --> D[Feature Engineering]
    D --> E[Model Training]
    E --> Training
    Training --> F[Tier Assignment]
    F --> G[Outputs]

    subgraph Training[Model Training Details]
        E0[4a. Grouping based on distribution] --> E1[4b. Train per group]
        E1 --> E2[4c. Combine predictions]
        E2 --> E3[4d. Save model]
    end

```
