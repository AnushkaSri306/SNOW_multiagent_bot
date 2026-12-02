from pydantic_settings import BaseSettings,SettingsConfigDict
# whatever values are written here will be the default values, first env will be checked
#if not found in env then if default val is presetn here that will be taken

#model_config-"Jab bhi koi Settings() banaye, .env naam ki file dhundo (usi folder me jahan se script run ho rahi hai) aur usme jo bhi KEY=VALUE lines hain unhe read karke matching fields me daal do."
#we dont have env files in prod-jab tum Azure pe deploy karoge, tab .env file nahi hogi, seedha environment variables set honge server pe, aur wahi automatically use ho jayenge bina code change kiye.
class Settings(BaseSettings):
    model_config=SettingsConfigDict(env_file='.env')
    snow_url:str=""
    snow_user:str=""
    snow_psw:str=""
    snow_table:str=""
    groq_api_key:str=""

settings = Settings()
print(settings.snow_url)
print(settings.snow_user)

