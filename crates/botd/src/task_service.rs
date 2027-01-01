//! Composition for native scheduled-task verification and execution.

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::thread;

use bot_adapters::chat_bans::ChatBanRepository;
use bot_adapters::firecrawl::ReqwestFirecrawlTransport;
use bot_adapters::openrouter_chat::{OpenRouterPricingCache, ReqwestOpenRouterTransport};
use bot_adapters::redis_connection::RedisEndpoint;
use bot_adapters::redis_creditless_cap::RedisCreditlessCap;
use bot_adapters::redis_poll_store::RedisPollStore;
use bot_adapters::redis_task_store::{RedisTaskStore, task_execution_key};
use bot_adapters::telegram_http::ReqwestTelegramTransport;
use bot_core::locale::Locale;
use bot_core::scheduled_tasks::ScheduledTask;
use thiserror::Error;

use crate::composition::{
    ImageGeneration, ProductionTaskBilling, ProductionToolFactory, TelegramActionSink,
    TelegramDeliveryCoordinator, TelegramGroupAuthorizer,
};
use crate::conversation_adapters::PostgresConversationBilling;
use crate::firecrawl_tool::FirecrawlScheduledWebSearch;
use crate::native_ai::{
    ActionTaskMessenger, OpenRouterTaskProvider, PRIMARY_CHAT_MODEL, PostgresTaskBilling,
};
use crate::poll_tools::{PollTool, PollToolContext, TelegramPollSender};
use crate::scheduler::{
    ScheduledTaskExecutor, SchedulerMode, SchedulerSettings, SchedulerStep,
    TaskExecutionDisposition, TaskScheduler,
};
use crate::task_executor::{
    NativeTaskExecutor, StderrTaskDiagnostics, TaskExecutionJournal, TaskExecutionState,
    current_unix_timestamp,
};

use crate::task_payer::{ChatIgnoredMembers, ChatTaskPayerPolicy};
use crate::venice::{VeniceOptions, stored_chat_models};

pub(crate) const TASK_EXECUTION_TTL_SECONDS: i64 = 86_400 * 7;

impl TaskExecutionJournal for RedisTaskStore {
    type Error = String;

    fn load(&mut self, execution_id: &str) -> Result<Option<TaskExecutionState>, Self::Error> {
        let key = task_execution_key(execution_id);
        self.get(&key)
            .map_err(crate::error_text)?
            .map(|payload| serde_json::from_str(&payload).map_err(crate::error_text))
            .transpose()
    }

    fn save(&mut self, execution_id: &str, state: &TaskExecutionState) -> Result<(), Self::Error> {
        let key = task_execution_key(execution_id);
        let payload = serde_json::to_string(state).map_err(crate::error_text)?;
        self.setex(&key, TASK_EXECUTION_TTL_SECONDS, &payload)
            .map(|_saved| ())
            .map_err(crate::error_text)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct VerificationExecutor;

impl ScheduledTaskExecutor for VerificationExecutor {
    type Error = Infallible;

    fn execute(
        &mut self,
        _task: &ScheduledTask,
        _execution_id: &str,
    ) -> Result<TaskExecutionDisposition, Self::Error> {
        Ok(TaskExecutionDisposition::Retry)
    }
}

pub type TaskVerifier = TaskScheduler<RedisTaskStore, VerificationExecutor>;

type ConcreteExecutor = NativeTaskExecutor<
    OpenRouterTaskProvider<ReqwestOpenRouterTransport>,
    ProductionTaskBilling,
    ActionTaskMessenger<TelegramActionSink<ReqwestTelegramTransport>>,
    RedisTaskStore,
    StderrTaskDiagnostics,
>;

pub type ConcreteTaskScheduler = TaskScheduler<RedisTaskStore, ConcreteExecutor>;

pub struct TaskServiceOptions<'a> {
    pub redis_endpoint: &'a RedisEndpoint,
    pub database_url: &'a str,
    pub telegram_token: &'a str,
    pub openrouter_api_key: &'a str,
    pub openrouter_base_url: &'a str,
    pub openrouter_pricing: Arc<OpenRouterPricingCache>,
    pub venice: Option<&'a VeniceOptions>,
    pub firecrawl_api_key: Option<&'a str>,
    pub coinmarketcap_key: Option<&'a str>,
    pub system_prompt: &'a str,
    pub owner_token: &'a str,
    pub mode: SchedulerMode,
    pub telegram_delivery: TelegramDeliveryCoordinator,
}

#[derive(Debug, Error)]
pub enum TaskServiceError {
    #[error("could not construct the scheduled-task Redis store: {0}")]
    Redis(#[from] bot_adapters::redis_task_store::RedisTaskStoreError),
    #[error("could not construct the hourly allowance Redis store: {0}")]
    Allowance(#[from] bot_adapters::redis_creditless_cap::RedisCreditlessCapError),
    #[error("could not construct the scheduled-poll Redis store: {0}")]
    PollStore(#[from] bot_adapters::redis_poll_store::RedisPollStoreError),
    #[error("could not construct the OpenRouter transport: {0}")]
    OpenRouter(#[from] bot_adapters::openrouter_chat::OpenRouterChatError),
    #[error("could not construct the Firecrawl transport: {0}")]
    Firecrawl(#[from] bot_adapters::firecrawl::TransportError),
    #[error("could not construct the Telegram transport: {0:?}")]
    Telegram(bot_adapters::telegram_http::TransportFailureKind),
    #[error("could not construct the scheduled-task engine: {0}")]
    Scheduler(#[from] crate::scheduler::SchedulerError),
}

pub fn build_task_verifier(
    endpoint: &RedisEndpoint,
    owner_token: &str,
) -> Result<TaskVerifier, TaskServiceError> {
    Ok(TaskScheduler::new(
        RedisTaskStore::new(endpoint)?,
        VerificationExecutor,
        SchedulerMode::Verify,
        SchedulerSettings::default(),
        owner_token,
    )?)
}

pub fn verify_tasks_once(
    endpoint: &RedisEndpoint,
    owner_token: &str,
    now: i64,
) -> Result<SchedulerStep, TaskServiceError> {
    Ok(build_task_verifier(endpoint, owner_token)?.step(now)?)
}

pub fn build_task_scheduler(
    options: TaskServiceOptions<'_>,
) -> Result<ConcreteTaskScheduler, TaskServiceError> {
    let pricing = options.openrouter_pricing;
    let firecrawl_api_key = options.firecrawl_api_key.filter(|key| !key.is_empty());
    let billing: ProductionTaskBilling = Arc::new(Mutex::new(
        PostgresTaskBilling::new(
            PostgresConversationBilling::new(options.database_url)
                .with_creditless_cap(RedisCreditlessCap::new(options.redis_endpoint)?),
            PRIMARY_CHAT_MODEL,
        )
        .with_payer_policy(Box::new(
            ChatTaskPayerPolicy::new(options.database_url).with_admin_check(Box::new(
                TelegramGroupAuthorizer::new(
                    ReqwestTelegramTransport::new().map_err(TaskServiceError::Telegram)?,
                    options.telegram_token,
                    options.redis_endpoint,
                ),
            )),
        ))
        .with_openrouter_pricing(Arc::clone(&pricing))
        .with_web_search(firecrawl_api_key.is_some()),
    ));
    let mut provider = OpenRouterTaskProvider::new(
        ReqwestOpenRouterTransport::new()?,
        options.openrouter_api_key,
        options.openrouter_base_url,
        PRIMARY_CHAT_MODEL,
        options.system_prompt,
    )
    .with_openrouter_pricing(Arc::clone(&pricing))
    // Web search and polls stay with the task's own billed search and
    // delayed poll; the factory adds every other tool chat uses.
    .with_tools(Box::new(
        ProductionToolFactory::new(
            options.redis_endpoint,
            options.database_url,
            options.coinmarketcap_key.map(str::to_owned),
            None,
        )
        .with_telegram_token(options.telegram_token)
        .with_openrouter_pricing(Arc::clone(&pricing))
        .with_task_image_generation(ImageGeneration {
            api_key: options.openrouter_api_key.to_owned(),
            base_url: options.openrouter_base_url.to_owned(),
            venice: options.venice.cloned(),
            billing: Arc::clone(&billing),
        }),
    ));
    if let Some(venice) = options.venice {
        provider = provider.with_uncensored_model(venice);
    }
    if let Some(api_key) = firecrawl_api_key {
        provider = provider.with_web_search(Box::new(FirecrawlScheduledWebSearch::new(
            ReqwestFirecrawlTransport::new()?,
            thread::sleep,
            api_key,
        )));
    }
    let action_transport = ReqwestTelegramTransport::new().map_err(TaskServiceError::Telegram)?;
    let messenger = ActionTaskMessenger::new(
        TelegramActionSink::new(action_transport, options.telegram_token)
            .with_delivery_coordinator(options.telegram_delivery),
    )
    .with_polls(Box::new(PollTool::new(
        TelegramPollSender::new(options.telegram_token).map_err(TaskServiceError::Telegram)?,
        RedisPollStore::new(options.redis_endpoint)?,
        current_unix_timestamp,
        PollToolContext {
            chat_id: 0,
            reply_to_message_id: None,
            locale: Locale::Es,
        },
    )));
    let journal = RedisTaskStore::new(options.redis_endpoint)?;
    let executor =
        NativeTaskExecutor::new(provider, billing, messenger, journal, StderrTaskDiagnostics)
            .with_member_filter(Box::new(ChatIgnoredMembers::new(
                Box::new(ChatBanRepository::new(options.database_url)),
                Box::new(TelegramGroupAuthorizer::new(
                    ReqwestTelegramTransport::new().map_err(TaskServiceError::Telegram)?,
                    options.telegram_token,
                    options.redis_endpoint,
                )),
            )))
            // Read stored image and chat models even without Venice; without a
            // Venice key, chat mode normalizes to standard while preserving the
            // chat's selected standard image model.
            .with_chat_models(stored_chat_models(
                options.database_url,
                options.venice.is_some(),
            ));
    Ok(TaskScheduler::new(
        RedisTaskStore::new(options.redis_endpoint)?,
        executor,
        options.mode,
        SchedulerSettings::default(),
        options.owner_token,
    )?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bot_adapters::openrouter_chat::OpenRouterPricingCache;
    use bot_adapters::redis_connection::RedisEndpoint;
    use bot_adapters::redis_task_store::RedisTaskStore;
    use bot_core::scheduled_tasks::{ScheduledTask, TaskId, TaskSchedule};

    use super::{
        TaskServiceError, TaskServiceOptions, VerificationExecutor, build_task_scheduler,
        build_task_verifier, verify_tasks_once,
    };
    use crate::composition::TelegramDeliveryCoordinator;
    use crate::scheduler::{
        ScheduledTaskExecutor, SchedulerError, SchedulerMode, TaskExecutionDisposition,
    };
    use crate::task_executor::{TaskExecutionJournal, TaskExecutionState};
    use crate::venice::VeniceOptions;

    #[test]
    fn authoritative_composition_is_side_effect_free_until_the_scheduler_steps()
    -> crate::test_env::TestResult {
        assert!(super::current_unix_timestamp() > 1_700_000_000);
        let pricing =
            OpenRouterPricingCache::new("synthetic-key", "https://synthetic.invalid/api/v1");
        let pricing = Arc::new(pricing?);
        let venice = VeniceOptions {
            api_key: "synthetic-venice-key".to_owned(),
            base_url: "https://venice.example.test/api/v1".to_owned(),
        };
        for (firecrawl_api_key, venice) in [
            (None, None),
            (Some(""), None),
            (Some("synthetic-search-key"), Some(&venice)),
        ] {
            let scheduler = build_task_scheduler(TaskServiceOptions {
                redis_endpoint: &RedisEndpoint {
                    host: "synthetic.invalid".to_owned(),
                    port: 6379,
                    password: Some("synthetic-password".to_owned()),
                },
                database_url: "postgresql://synthetic.invalid/database",
                telegram_token: "synthetic-token",
                openrouter_api_key: "synthetic-key",
                openrouter_base_url: "https://synthetic.invalid/api/v1",
                openrouter_pricing: Arc::clone(&pricing),
                venice,
                firecrawl_api_key,
                coinmarketcap_key: firecrawl_api_key,
                system_prompt: "synthetic persona",
                owner_token: "synthetic-owner",
                mode: SchedulerMode::Authoritative,
                telegram_delivery: TelegramDeliveryCoordinator::default(),
            })?;
            // Both with and without Venice, the scheduler reads stored chat
            // settings (and propagates read failures instead of falling back).
            assert!(scheduler.executor().read_chat_models("1").is_err());
        }
        crate::test_env::database_url().map_or(Ok(()), |url| {
            assert_scheduler_reads_stored_image_models(&url, &pricing, &venice)
        })
    }

    fn assert_scheduler_reads_stored_image_models(
        database_url: &str,
        pricing: &Arc<OpenRouterPricingCache>,
        venice: &VeniceOptions,
    ) -> crate::test_env::TestResult {
        use bot_adapters::chat_config::ChatConfigRepository;
        use bot_core::chat_config::ChatConfig;
        use bot_core::chat_model::ChatModel;
        use bot_core::image_model::{
            ChatModels, SelectedImageModels, StandardImageModel, UncensoredImageModel,
        };

        let chat = crate::test_env::unique("task-service-models");
        ChatConfigRepository::new(database_url).set(
            &chat,
            &ChatConfig {
                ai_model: ChatModel::Uncensored,
                image_model: StandardImageModel::Flux,
                uncensored_image_model: UncensoredImageModel::Lustify,
                ..ChatConfig::default()
            },
        )?;
        let make = |venice| {
            build_task_scheduler(TaskServiceOptions {
                redis_endpoint: &RedisEndpoint {
                    host: "synthetic.invalid".to_owned(),
                    port: 6379,
                    password: None,
                },
                database_url,
                telegram_token: "synthetic-token",
                openrouter_api_key: "synthetic-key",
                openrouter_base_url: "https://synthetic.invalid/api/v1",
                openrouter_pricing: Arc::clone(pricing),
                venice,
                firecrawl_api_key: None,
                coinmarketcap_key: None,
                system_prompt: "synthetic persona",
                owner_token: "synthetic-owner",
                mode: SchedulerMode::Authoritative,
                telegram_delivery: TelegramDeliveryCoordinator::default(),
            })
        };
        let without_venice = make(None)?;
        assert_eq!(
            without_venice.executor().read_chat_models(&chat),
            Ok(ChatModels {
                chat: ChatModel::Standard,
                images: SelectedImageModels {
                    standard: StandardImageModel::Flux,
                    uncensored: UncensoredImageModel::Lustify,
                },
            })
        );
        let with_venice = make(Some(venice))?;
        assert_eq!(
            with_venice.executor().read_chat_models(&chat),
            Ok(ChatModels {
                chat: ChatModel::Uncensored,
                images: SelectedImageModels {
                    standard: StandardImageModel::Flux,
                    uncensored: UncensoredImageModel::Lustify,
                },
            })
        );
        Ok(())
    }

    #[test]
    fn verification_service_composes_and_steps_against_local_redis() -> Result<(), String> {
        test_redis_endpoint().map_or(Ok(()), |endpoint| assert_verification_service(&endpoint))
    }

    fn test_redis_endpoint() -> Option<RedisEndpoint> {
        crate::test_env::redis_endpoint()
    }

    fn assert_verification_service(endpoint: &RedisEndpoint) -> Result<(), String> {
        let endpoint = endpoint.clone();
        assert!(build_task_verifier(&endpoint, "synthetic-verifier").is_ok());
        assert!(verify_tasks_once(&endpoint, "synthetic-verifier", 1_700_000_000).is_ok());

        let execution_id = crate::test_env::unique("synthetic-journal");
        let mut journal = RedisTaskStore::new(&endpoint).map_err(crate::error_text)?;
        assert!(TaskExecutionJournal::load(&mut journal, &execution_id)?.is_none());
        let state: TaskExecutionState = serde_json::from_value(serde_json::json!({
            "response": "synthetic response",
            "billing_segments": [],
            "kind": "success",
            "billing_finalized": true,
            "delivered": false,
            "delivery_attempts": 1
        }))
        .map_err(crate::error_text)?;
        TaskExecutionJournal::save(&mut journal, &execution_id, &state)?;
        assert_eq!(
            TaskExecutionJournal::load(&mut journal, &execution_id)?,
            Some(state)
        );

        let task = ScheduledTask {
            id: TaskId::new("synthetic-task").map_err(crate::error_text)?,
            chat_id: "synthetic-chat".to_owned(),
            text: "synthetic task".to_owned(),
            user_name: "synthetic-user".to_owned(),
            user_id: Some(42),
            schedule: TaskSchedule::Once,
            timezone_offset: 0,
            locale: "en".to_owned(),
            schedule_anchor_at: Some(1_700_000_000),
            next_run_at: Some(1_700_000_000),
            last_execution_id: None,
            resume_at: None,
        };
        assert_eq!(
            VerificationExecutor.execute(&task, &execution_id),
            Ok(TaskExecutionDisposition::Retry)
        );
        Ok(())
    }

    #[test]
    fn empty_owner_tokens_are_rejected_by_both_service_builders() -> crate::test_env::TestResult {
        let endpoint = RedisEndpoint {
            host: "synthetic.invalid".to_owned(),
            port: 6379,
            password: None,
        };
        assert!(matches!(
            build_task_verifier(&endpoint, ""),
            Err(TaskServiceError::Scheduler(SchedulerError::EmptyOwnerToken))
        ));
        let pricing =
            OpenRouterPricingCache::new("synthetic-key", "https://synthetic.invalid/api/v1");
        let pricing = Arc::new(pricing?);
        let result = build_task_scheduler(TaskServiceOptions {
            redis_endpoint: &endpoint,
            database_url: "postgresql://synthetic.invalid/database",
            telegram_token: "synthetic-token",
            openrouter_api_key: "synthetic-key",
            openrouter_base_url: "https://synthetic.invalid/api/v1",
            openrouter_pricing: pricing,
            venice: None,
            firecrawl_api_key: None,
            coinmarketcap_key: None,
            system_prompt: "synthetic persona",
            owner_token: "",
            mode: SchedulerMode::Authoritative,
            telegram_delivery: TelegramDeliveryCoordinator::default(),
        });
        assert!(matches!(
            result,
            Err(TaskServiceError::Scheduler(SchedulerError::EmptyOwnerToken))
        ));
        Ok(())
    }
}
