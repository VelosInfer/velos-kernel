//! Backend discovery: the process-wide directory of [`BackendPlugin`]s.
//!
//! This is the top of the handle chain and the caller's entry point into the
//! interface, which is why it sits beside [`Executor`](crate::executor::Executor)
//! rather than with the backend contract in [`backend`](crate::backend): that
//! module holds only traits a backend must implement, whereas *choosing* a
//! backend is something the caller does.

use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use crate::backend::{BackendPlugin, KernelBackend};
use crate::error::{KernelError, Result};

/// Process-wide directory of backends.
///
/// Registration is a start-up act with no natural owner — the engine registers
/// plugins long before it knows which device a request lands on — so this is a
/// process singleton reached through [`Registry::global`] rather than a handle
/// threaded through call signatures.
///
/// Which backends exist is decided entirely by whoever calls
/// [`Registry::register`], which is also the only place in a process that names
/// concrete backend crates.
///
/// Plugin code is never run while the internal lock is held, so a plugin is
/// free to consult the registry, block, or panic without wedging it.
#[derive(Default)]
pub struct Registry {
    plugins: RwLock<Vec<Arc<dyn BackendPlugin>>>,
}

impl Registry {
    /// The process-wide registry, created empty on first use.
    pub fn global() -> &'static Registry {
        static GLOBAL: OnceLock<Registry> = OnceLock::new();
        GLOBAL.get_or_init(Registry::new)
    }

    /// A separate empty registry, for tests that must not see each other's
    /// registrations. Normal code uses [`Registry::global`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a plugin. Registering a name twice replaces the earlier entry,
    /// which is what lets a deployment override a built-in backend.
    ///
    /// Infallible: whether the backend is *usable* is
    /// [`BackendPlugin::is_available`]'s answer, asked at selection time, so
    /// registration itself has nothing to reject.
    pub fn register(&self, plugin: Arc<dyn BackendPlugin>) {
        let name = plugin.name();
        let mut plugins = self
            .plugins
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        match plugins.iter().position(|p| p.name() == name) {
            // Replace in place: an override keeps the original's position, so
            // registration order stays predictable.
            Some(index) => plugins[index] = plugin,
            None => plugins.push(plugin),
        }
    }

    /// Names of all registered plugins, whether or not they are available.
    pub fn registered(&self) -> Vec<&'static str> {
        self.snapshot().iter().map(|p| p.name()).collect()
    }

    /// Names of the plugins that report themselves usable on this host.
    pub fn available(&self) -> Vec<&'static str> {
        self.snapshot()
            .iter()
            .filter(|p| p.is_available())
            .map(|p| p.name())
            .collect()
    }

    /// Instantiates a backend by name, for explicit configuration.
    pub fn get(&self, name: &str) -> Result<Arc<dyn KernelBackend>> {
        self.snapshot()
            .into_iter()
            .find(|p| p.name() == name && p.is_available())
            .ok_or_else(|| KernelError::BackendUnavailable(name.to_owned()))?
            .instantiate()
    }

    /// Instantiates the available plugin with the highest
    /// [`BackendPlugin::priority`]. Equal priorities are broken in favour of the
    /// most recently registered plugin.
    pub fn select_best(&self) -> Result<Arc<dyn KernelBackend>> {
        self.snapshot()
            .into_iter()
            .filter(|p| p.is_available())
            .max_by_key(|p| p.priority())
            .ok_or_else(|| KernelError::BackendUnavailable("any".to_owned()))?
            .instantiate()
    }

    /// Copy of the plugin list, so plugin calls happen outside the lock.
    fn snapshot(&self) -> Vec<Arc<dyn BackendPlugin>> {
        self.plugins
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::backend::DeviceContext;
    use crate::device::{DeviceId, DeviceProperties};

    /// Stands in for a real backend: the registry only ever calls `name`.
    struct FakeBackend(&'static str);

    impl KernelBackend for FakeBackend {
        fn name(&self) -> &'static str {
            self.0
        }

        fn devices(&self) -> Result<Vec<DeviceId>> {
            Ok(Vec::new())
        }

        fn device_properties(&self, device: DeviceId) -> Result<DeviceProperties> {
            Err(KernelError::DeviceUnavailable(device))
        }

        fn open(&self, device: DeviceId) -> Result<Arc<dyn DeviceContext>> {
            Err(KernelError::DeviceUnavailable(device))
        }
    }

    struct FakePlugin {
        name: &'static str,
        priority: i32,
        available: bool,
    }

    impl BackendPlugin for FakePlugin {
        fn name(&self) -> &'static str {
            self.name
        }

        fn priority(&self) -> i32 {
            self.priority
        }

        fn is_available(&self) -> bool {
            self.available
        }

        fn instantiate(&self) -> Result<Arc<dyn KernelBackend>> {
            Ok(Arc::new(FakeBackend(self.name)))
        }
    }

    fn plugin(name: &'static str, priority: i32, available: bool) -> Arc<dyn BackendPlugin> {
        Arc::new(FakePlugin {
            name,
            priority,
            available,
        })
    }

    #[test]
    fn select_best_takes_the_highest_priority_available_plugin() {
        let registry = Registry::new();
        registry.register(plugin("cpu", i32::MIN, true));
        registry.register(plugin("gpu", 100, true));
        registry.register(plugin("npu", 200, false));

        assert_eq!(registry.registered(), ["cpu", "gpu", "npu"]);
        assert_eq!(registry.available(), ["cpu", "gpu"]);
        assert_eq!(registry.select_best().unwrap().name(), "gpu");
    }

    #[test]
    fn unknown_and_unusable_names_both_report_backend_unavailable() {
        let registry = Registry::new();
        registry.register(plugin("gpu", 0, false));

        for name in ["gpu", "nope"] {
            // Matched rather than `unwrap_err`ed: `Arc<dyn KernelBackend>` is
            // not `Debug`, so the `Ok` side cannot be unwrapped.
            match registry.get(name) {
                Err(KernelError::BackendUnavailable(reported)) => assert_eq!(reported, name),
                _ => panic!("expected backend `{name}` to be reported unavailable"),
            }
        }
        assert!(registry.select_best().is_err());
    }

    #[test]
    fn re_registering_a_name_replaces_it_in_place() {
        let registry = Registry::new();
        registry.register(plugin("cpu", i32::MIN, true));
        registry.register(plugin("gpu", 100, true));
        // A deployment overrides the built-in `gpu` with one that opts out.
        registry.register(plugin("gpu", 100, false));

        assert_eq!(registry.registered(), ["cpu", "gpu"]);
        assert_eq!(registry.select_best().unwrap().name(), "cpu");
    }
}
