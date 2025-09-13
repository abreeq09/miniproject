import pandas as pd
import numpy as np

#create a simple, synthetic dataset
data = {
    'Size_sqrt': np.random.randint(800, 3000, 100),
    'Bedrooms': np.random.randint(2, 6, 100),
    'Age_years': np.random.randint(1, 40, 100),
}

df = pd.DataFrame(data)

df['Price'] = (
            50000 +                   
            df['Size_sqrt'] * 150 +  
            df['Bedrooms'] * 20000 +
            (40 - df['Age_years']) * 1500 + np.random.normal(0, 10000, 100)).astype(int)

df.to_csv('house_pricess.csv', index=False)
print("Dataset created and saved to house_pricess.csv")