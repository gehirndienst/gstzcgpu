// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

#[test]
fn plugin_registers_with_expected_element_count() {
    use gst::prelude::*;
    assert!(
        gst::init().is_ok(),
        "GStreamer must be available on this host"
    );

    let expected: &[&str] = if cfg!(feature = "cuda") && cfg!(feature = "nvmm") {
        &[
            "zcgpucudasink",
            "zcgpucudasrc",
            "zcgpunvmmsink",
            "zcgpunvmmsrc",
        ]
    } else if cfg!(feature = "cuda") {
        &["zcgpucudasink", "zcgpucudasrc"]
    } else if cfg!(feature = "nvmm") {
        &["zcgpunvmmsink", "zcgpunvmmsrc"]
    } else {
        &[]
    };

    gstzcgpu::plugin_register_static().expect("static plugin registration must succeed");

    let registry = gst::Registry::get();
    let features = registry.features_by_plugin("zcgpu");
    assert_eq!(
        features.len(),
        expected.len(),
        "plugin zcgpu must expose {} elements for the active feature set",
        expected.len()
    );

    for name in expected {
        let factory = gst::ElementFactory::find(name)
            .unwrap_or_else(|| panic!("element factory {name} not found"));
        assert_eq!(
            factory.plugin_name().as_deref(),
            Some("zcgpu"),
            "{name} belongs to a different plugin"
        );
    }

    for name in expected {
        let el = gst::ElementFactory::make(name).build().unwrap();
        assert!(!el.property::<bool>("stage-messages"));
        el.set_property("stage-messages", true);
        assert!(el.property::<bool>("stage-messages"));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_sink_element_finalizes() {
    use gst::prelude::*;
    gst::init().unwrap();
    gstzcgpu::plugin_register_static().expect("static plugin registration must succeed");
    let el = gst::ElementFactory::make("zcgpucudasink").build().unwrap();
    let weak = el.downgrade();
    drop(el);
    assert!(weak.upgrade().is_none(), "element leaked (ref cycle)");
}

#[cfg(feature = "nvmm")]
#[test]
fn nvmm_sink_element_finalizes() {
    use gst::prelude::*;
    gst::init().unwrap();
    gstzcgpu::plugin_register_static().expect("static plugin registration must succeed");
    let el = gst::ElementFactory::make("zcgpunvmmsink").build().unwrap();
    let weak = el.downgrade();
    drop(el);
    assert!(weak.upgrade().is_none(), "element leaked (ref cycle)");
}
